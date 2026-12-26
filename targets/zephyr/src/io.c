/*
 * file: io.c
 * Description: Device I/O channels of the runner. The channels are child
 * nodes of the devicetree node "copapy,io-channels" (see
 * dts/bindings/copapy,io-channels.yaml), numbered in the order of
 * definition. The kind of a channel follows from its property:
 *   gpios        gpio_in / gpio_out  int32, 0: inactive, else active
 *   pwms         pwm_out             float, duty cycle 0..1
 *   encoder      encoder_in          int32, position count
 *   io-channels  adc_in              int32, raw conversion result
 *
 * Channels are read and written in the interrupt of the task tick (see
 * runmem.h). The Zephyr drivers initialize the peripherals, PWM, encoder
 * and ADC are accessed by registers since their driver functions block.
 */

#include <stdio.h>
#include <string.h>
#include <zephyr/kernel.h>
#include <zephyr/init.h>
#include <zephyr/drivers/gpio.h>
#include <zephyr/drivers/pwm.h>
#include <zephyr/sys/byteorder.h>
#include "runmem.h"
#include "tasks.h"
#include "protocol.h"

enum kind {
    GPIO_IN = IO_KIND_GPIO_IN,
    GPIO_OUT = IO_KIND_GPIO_OUT,
    PWM_OUT = IO_KIND_PWM_OUT,
    ENCODER_IN = IO_KIND_ENCODER_IN,
    ADC_IN = IO_KIND_ADC_IN
};

struct channel {
    const char *name;
    enum kind kind;
    struct gpio_dt_spec gpio;    /* GPIO */
    struct pwm_dt_spec pwm;      /* PWM */
    const struct device *dev;    /* encoder, ADC */
    uintptr_t base;              /* registers of the PWM, encoder or ADC (ESP32 ADC: unit) */
    uint32_t index;              /* PWM submodule, encoder unit, ADC input */
};

#define IO_NODE DT_COMPAT_GET_ANY_STATUS_OKAY(copapy_io_channels)

#define GPIO_CHANNEL(node) \
    .kind = DT_PROP(node, output) ? GPIO_OUT : GPIO_IN, \
    .gpio = GPIO_DT_SPEC_GET(node, gpios),

#if defined(CONFIG_HAS_MCUX)
/* FlexPWM: the controller node is a submodule of the PWM module */
#define PWM_REGS(node) \
    .base = DT_REG_ADDR(DT_PARENT(DT_PWMS_CTLR(node))), \
    .index = DT_PROP(DT_PWMS_CTLR(node), index),
#elif defined(CONFIG_SOC_FAMILY_ESPRESSIF_ESP32)
/* LEDC: the channel follows from the channel number */
#define PWM_REGS(node) .base = DT_REG_ADDR(DT_PWMS_CTLR(node)),
#else
/* RP2350: slice and output follow from the channel number */
#define PWM_REGS(node)
#endif

#ifdef CONFIG_SOC_FAMILY_ESPRESSIF_ESP32
/* PCNT: the encoder is a unit (child node) of the pulse counter */
#define ENCODER_DEV(enc) DT_PARENT(enc)
#define ENCODER_INDEX(enc) DT_REG_ADDR(enc)
/* ADC unit (adc_unit_t) instead of the registers */
#define ADC_REG_BASE(adc) (DT_PROP(adc, unit) - 1)
#else
#define ENCODER_DEV(enc) enc
#define ENCODER_INDEX(enc) 0
#define ADC_REG_BASE(adc) DT_REG_ADDR(adc)
#endif

#define PWM_CHANNEL(node) \
    .kind = PWM_OUT, \
    .pwm = PWM_DT_SPEC_GET(node), \
    PWM_REGS(node)

#define ENCODER_CHANNEL(node) \
    .kind = ENCODER_IN, \
    .dev = DEVICE_DT_GET(ENCODER_DEV(DT_PHANDLE(node, encoder))), \
    .base = DT_REG_ADDR(ENCODER_DEV(DT_PHANDLE(node, encoder))), \
    .index = ENCODER_INDEX(DT_PHANDLE(node, encoder)),

#define ADC_CHANNEL(node) \
    .kind = ADC_IN, \
    .dev = DEVICE_DT_GET(DT_IO_CHANNELS_CTLR(node)), \
    .base = ADC_REG_BASE(DT_IO_CHANNELS_CTLR(node)), \
    .index = DT_IO_CHANNELS_INPUT(node),

#define CHANNEL(node) {                                                     \
    .name = DT_NODE_FULL_NAME(node),                                        \
    COND_CODE_1(DT_NODE_HAS_PROP(node, gpios), (GPIO_CHANNEL(node)),        \
    (COND_CODE_1(DT_NODE_HAS_PROP(node, pwms), (PWM_CHANNEL(node)),         \
    (COND_CODE_1(DT_NODE_HAS_PROP(node, encoder), (ENCODER_CHANNEL(node)),  \
    (ADC_CHANNEL(node)))))))                                                \
},

#if DT_NODE_EXISTS(IO_NODE)
static const struct channel channels[] = {DT_FOREACH_CHILD(IO_NODE, CHANNEL)};
#else
static const struct channel channels[] = {};
#endif

#define CHANNEL_COUNT ARRAY_SIZE(channels)

static bool channel_ready[CHANNEL_COUNT + 1];

/* Register access for NXP i.MX RT (FlexPWM, ENC, 12 bit ADC) */
#if defined(CONFIG_HAS_MCUX)
#include <fsl_adc.h>
#include <fsl_enc.h>
#include <fsl_pwm.h>

static void pwm_write_pulse(const struct channel *ch, uint32_t pulse) {
    PWM_Type *base = (PWM_Type *)ch->base;

    /* Edge aligned PWM (set up by the driver): output A ends at VAL3, B at VAL5 */
    if (ch->pwm.channel == 0) {
        base->SM[ch->index].VAL3 = (uint16_t)pulse;
    } else {
        base->SM[ch->index].VAL5 = (uint16_t)pulse;
    }
    PWM_SetPwmLdok(base, (uint8_t)(1U << ch->index), true);
}

static int32_t encoder_read(const struct channel *ch) {
    return (int32_t)ENC_GetPositionValue((ENC_Type *)ch->base);
}

static int32_t adc_convert(const struct channel *ch) {
    ADC_Type *base = (ADC_Type *)ch->base;
    adc_channel_config_t config = {.channelNumber = ch->index};

    /* Conversion takes about 1-2 us, a missing result is reported as -1 */
    ADC_SetChannelConfig(base, 0, &config);
    for (int i = 0; i < 10000; i++) {
        if (ADC_GetChannelStatusFlags(base, 0)) return (int32_t)ADC_GetChannelConversionValue(base, 0);
    }
    return -1;
}

/* Register access for Raspberry Pi RP2350 (PWM slices, 12 bit ADC) */
#elif defined(CONFIG_SOC_FAMILY_RPI_PICO)
/* Only the register definitions: hardware/gpio.h of the SDK defines GPIO_IN
   and GPIO_OUT */
#include <hardware/structs/adc.h>
#include <hardware/structs/pwm.h>

static void pwm_write_pulse(const struct channel *ch, uint32_t pulse) {
    /* Channel n: slice n / 2, output A (low half of CC) or B (high half),
       see pwm_rpi_pico.c. CC is double buffered, the value takes effect at
       the end of the period. 16 bit writes are not possible (APB writes are
       replicated to all byte lanes), the half is replaced atomically. */
    uint32_t shift = (ch->pwm.channel % 2) ? PWM_CH0_CC_B_LSB : PWM_CH0_CC_A_LSB;

    hw_write_masked(&pwm_hw->slice[ch->pwm.channel / 2].cc, pulse << shift, 0xFFFFu << shift);
}

/* No quadrature decoder on the RP2350 */
static int32_t encoder_read(const struct channel *ch) { ARG_UNUSED(ch); return 0; }

static int32_t adc_convert(const struct channel *ch) {
    /* The ADC is enabled by the driver, a conversion takes 96 ADC clocks (2 us) */
    adc_hw->cs = (adc_hw->cs & ~ADC_CS_AINSEL_BITS) | (ch->index << ADC_CS_AINSEL_LSB) | ADC_CS_START_ONCE_BITS;
    for (int i = 0; i < 10000; i++) {
        if (adc_hw->cs & ADC_CS_READY_BITS) return (int32_t)(adc_hw->result & 0xFFF);
    }
    return -1;
}

/* Register access for Espressif ESP32-P4 (LEDC, PCNT, SAR ADC with the
   one-shot (RTC) controller) */
#elif defined(CONFIG_SOC_FAMILY_ESPRESSIF_ESP32)
#include <zephyr/drivers/adc.h>
#include <esp_private/regi2c_ctrl.h>
#include <hal/adc_ll.h>
#include <hal/ledc_ll.h>
#include <hal/pcnt_ll.h>

#define PLATFORM_PWM_SETUP
#define PLATFORM_ADC_SETUP
#define PLATFORM_INIT

static ledc_channel_t ledc_channel(const struct channel *ch) {
    /* Low speed channels only (ESP32-P4) */
    return (ledc_channel_t)(ch->pwm.channel % SOC_LEDC_CHANNEL_NUM);
}

static void pwm_write_pulse(const struct channel *ch, uint32_t pulse) {
    ledc_dev_t *hw = (ledc_dev_t *)ch->base;

    /* Pulse 0 .. 2^resolution, taken over at the end of the period */
    ledc_ll_set_duty_int_part(hw, LEDC_LOW_SPEED_MODE, ledc_channel(ch), pulse);
    ledc_ll_set_duty_start(hw, LEDC_LOW_SPEED_MODE, ledc_channel(ch));
    ledc_ll_ls_channel_update(hw, LEDC_LOW_SPEED_MODE, ledc_channel(ch));
}

/* The driver sets up the timer of a channel with its first pulse that is
   not 0 % or 100 % (those stop the channel): a pulse of one cycle, which
   rounds to the duty value 0. The duty value of 100 % is 2^resolution of
   the timer (a power of two, not the period in cycles). */
static uint32_t pwm_setup(const struct channel *ch) {
    ledc_dev_t *hw = (ledc_dev_t *)ch->base;
    uint64_t cycles_per_sec;
    ledc_timer_t timer;
    uint32_t resolution;

    if (!pwm_is_ready_dt(&ch->pwm) ||
        pwm_get_cycles_per_sec(ch->pwm.dev, ch->pwm.channel, &cycles_per_sec) != 0 ||
        pwm_set_cycles(ch->pwm.dev, ch->pwm.channel, (uint32_t)(ch->pwm.period * cycles_per_sec / NSEC_PER_SEC),
                       1, ch->pwm.flags) != 0) return 0;
    ledc_ll_get_channel_timer(hw, LEDC_LOW_SPEED_MODE, ledc_channel(ch), &timer);
    ledc_ll_get_duty_resolution(hw, LEDC_LOW_SPEED_MODE, timer, &resolution);
    pwm_write_pulse(ch, 0);
    return 1u << resolution;
}

/* The PCNT units count from -32766 to 32766 and are reset to 0 when they
   reach a limit (high-limit 32767, low-limit -32767 in the devicetree). The
   position is extended to 32 bit by the change modulo 32767 since the last
   read, which needs a read at least every 16383 counts: the encoders are
   also read by a timer every millisecond. */
#define ENCODER_LIMIT 32767
#define ENCODER_POLL_MS 1

#define CHECK_ENCODER_LIMITS(node) \
    IF_ENABLED(DT_NODE_HAS_PROP(node, encoder), ( \
        BUILD_ASSERT((int32_t)DT_PROP_OR(DT_PHANDLE(node, encoder), high_limit, 0) == ENCODER_LIMIT && \
                     (int32_t)DT_PROP_OR(DT_PHANDLE(node, encoder), low_limit, 0) == -ENCODER_LIMIT, \
                     "PCNT unit of " DT_NODE_FULL_NAME(node) " needs high-limit 32767 and low-limit -32767");))

#if DT_NODE_EXISTS(IO_NODE)
DT_FOREACH_CHILD(IO_NODE, CHECK_ENCODER_LIMITS)
#endif

static int32_t encoder_position[CHANNEL_COUNT + 1];
static int32_t encoder_count[CHANNEL_COUNT + 1];

static int32_t encoder_read(const struct channel *ch) {
    uint32_t i = (uint32_t)(ch - channels);
    unsigned int key = irq_lock();
    int32_t count = pcnt_ll_get_count((pcnt_dev_t *)ch->base, ch->index);
    int32_t delta = count - encoder_count[i];

    if (delta > ENCODER_LIMIT / 2) {
        delta -= ENCODER_LIMIT;
    } else if (delta < -ENCODER_LIMIT / 2) {
        delta += ENCODER_LIMIT;
    }
    encoder_count[i] = count;
    int32_t position = encoder_position[i] += delta;
    irq_unlock(key);
    return position;
}

static void encoder_poll(struct k_timer *timer) {
    ARG_UNUSED(timer);

    for (uint32_t i = 0; i < CHANNEL_COUNT; i++) {
        if (channels[i].kind == ENCODER_IN && channel_ready[i]) encoder_read(&channels[i]);
    }
}

static K_TIMER_DEFINE(encoder_timer, encoder_poll, NULL);

/* Attenuation 12 dB (range about 0 .. 3.1 V). The first read by the driver
   sets up the controller, the attenuation of the input and the calibration
   code, which are kept for the following conversions. */
static bool adc_setup(const struct channel *ch) {
    struct adc_channel_cfg config = {
        .gain = ADC_GAIN_1_4,
        .reference = ADC_REF_INTERNAL,
        .acquisition_time = ADC_ACQ_TIME_DEFAULT,
        .channel_id = (uint8_t)ch->index,
    };
    uint16_t sample;
    struct adc_sequence sequence = {
        .channels = BIT(ch->index),
        .buffer = &sample,
        .buffer_size = sizeof(sample),
        .resolution = 12,
    };

    return adc_channel_setup(ch->dev, &config) == 0 && adc_read(ch->dev, &sequence) == 0;
}

static int32_t adc_convert(const struct channel *ch) {
    adc_unit_t unit = (adc_unit_t)ch->base;
    uint32_t done = unit == ADC_UNIT_1 ? ADC_LL_EVENT_ADC1_ONESHOT_DONE : ADC_LL_EVENT_ADC2_ONESHOT_DONE;

    /* A missing result is reported as -1 */
    adc_oneshot_ll_set_channel(unit, (adc_channel_t)ch->index);
    adc_oneshot_ll_start(unit);
    for (int i = 0; i < 10000; i++) {
        if (adc_oneshot_ll_get_event(done)) return (int32_t)adc_oneshot_ll_get_raw_result(unit);
    }
    return -1;
}

static void platform_init(void) {
    bool encoders = false, adcs = false;

    for (uint32_t i = 0; i < CHANNEL_COUNT; i++) {
        encoders |= channels[i].kind == ENCODER_IN && channel_ready[i];
        adcs |= channels[i].kind == ADC_IN && channel_ready[i];
    }
    /* The SAR ADC needs the analog I2C master clock, which the driver
       releases after each of its reads: one reference is kept */
    if (adcs) ANALOG_CLOCK_ENABLE();
    if (encoders) k_timer_start(&encoder_timer, K_MSEC(ENCODER_POLL_MS), K_MSEC(ENCODER_POLL_MS));
}
#else
static void pwm_write_pulse(const struct channel *ch, uint32_t pulse) { ARG_UNUSED(ch); ARG_UNUSED(pulse); }
static int32_t encoder_read(const struct channel *ch) { ARG_UNUSED(ch); return 0; }
static int32_t adc_convert(const struct channel *ch) { ARG_UNUSED(ch); return 0; }
#endif

#ifndef PLATFORM_PWM_SETUP
/* Sets up the period, returns the pulse of 100 % (the period in cycles) */
static uint32_t pwm_setup(const struct channel *ch) {
    uint64_t cycles_per_sec;

    if (!pwm_is_ready_dt(&ch->pwm) || pwm_set_pulse_dt(&ch->pwm, 0) != 0 ||
        pwm_get_cycles_per_sec(ch->pwm.dev, ch->pwm.channel, &cycles_per_sec) != 0) return 0;
    return (uint32_t)(ch->pwm.period * cycles_per_sec / NSEC_PER_SEC);
}
#endif

#ifndef PLATFORM_ADC_SETUP
static bool adc_setup(const struct channel *ch) { ARG_UNUSED(ch); return true; }
#endif

#ifndef PLATFORM_INIT
static void platform_init(void) {}
#endif

/* Pulse of a duty cycle of 100 %, set at start up */
static uint32_t pwm_full_scale[CHANNEL_COUNT + 1];

/* Pulse for a duty cycle (float bits) limited to 0..1, NaN gives 0,
   rounded. Integer arithmetic: the FPU is not used in the interrupt of the
   task tick (on the ESP32-P4 the first FPU instruction in an interrupt
   hangs the system). */
static uint32_t duty_to_pulse(uint32_t bits, uint32_t full_scale) {
    uint32_t exponent = (bits >> 23) & 0xFFu;

    if (bits & 0x80000000u) return 0;                              /* negative, -0, -NaN */
    if (exponent == 0xFFu) return (bits & 0x7FFFFFu) ? 0 : full_scale;  /* NaN, inf */
    if (exponent >= 127) return full_scale;                        /* >= 1 */
    if (exponent < 127 - 40) return 0;                             /* < 2^-40, also subnormal */

    /* duty = mantissa * 2^(exponent - 150), shift 24..63 */
    uint64_t product = (uint64_t)((bits & 0x7FFFFFu) | 0x800000u) * full_scale;
    uint32_t shift = 150 - exponent;
    return (uint32_t)((product + (1ull << (shift - 1))) >> shift);
}

static bool init_channel(uint32_t i) {
    const struct channel *ch = &channels[i];

    switch (ch->kind) {
        case GPIO_IN:
            return gpio_is_ready_dt(&ch->gpio) && gpio_pin_configure_dt(&ch->gpio, GPIO_INPUT) == 0;
        case GPIO_OUT:
            /* The level of an output is read back: some drivers disable the
               input buffer of output-only pins (RP2350), others do not
               support input and output together (NXP) but read back anyway */
            return gpio_is_ready_dt(&ch->gpio) &&
                   (gpio_pin_configure_dt(&ch->gpio, GPIO_OUTPUT_INACTIVE | GPIO_INPUT) == 0 ||
                    gpio_pin_configure_dt(&ch->gpio, GPIO_OUTPUT_INACTIVE) == 0);
        case PWM_OUT:
            pwm_full_scale[i] = pwm_setup(ch);
            return pwm_full_scale[i] != 0;
        case ADC_IN:
            return device_is_ready(ch->dev) && adc_setup(ch);
        default:
            return device_is_ready(ch->dev);
    }
}

static int io_init(void) {
    for (uint32_t i = 0; i < CHANNEL_COUNT; i++) {
        channel_ready[i] = init_channel(i);
    }
    platform_init();
    return 0;
}

SYS_INIT(io_init, APPLICATION, CONFIG_APPLICATION_INIT_PRIORITY);

void runmem_io_read(uint32_t channel, uint8_t *value) {
    int32_t result = 0;

    if (channel < CHANNEL_COUNT && channel_ready[channel]) {
        const struct channel *ch = &channels[channel];

        switch (ch->kind) {
            case GPIO_IN:
            case GPIO_OUT:  /* level of the output */
                result = gpio_pin_get_dt(&ch->gpio) > 0;
                break;
            case ENCODER_IN:
                result = encoder_read(ch);
                break;
            case ADC_IN:
                result = adc_convert(ch);
                break;
            default:
                break;
        }
    }
    memcpy(value, &result, sizeof(result));
}

void runmem_io_write(uint32_t channel, const uint8_t *value) {
    if (channel >= CHANNEL_COUNT || !channel_ready[channel]) return;
    const struct channel *ch = &channels[channel];

    if (ch->kind == GPIO_OUT) {
        int32_t level;

        memcpy(&level, value, sizeof(level));
        gpio_pin_set_dt(&ch->gpio, level != 0);
    } else if (ch->kind == PWM_OUT) {
        uint32_t duty;  /* float */

        memcpy(&duty, value, sizeof(duty));
        pwm_write_pulse(ch, duty_to_pulse(duty, pwm_full_scale[channel]));
    }
}

void runmem_io_list(void) {
    for (uint32_t i = 0; i < CHANNEL_COUNT; i++) {
        if (!channel_ready[i]) continue;
        /* uint16 channel, uint8 kind, name */
        uint8_t payload[MSG_MAX_PAYLOAD];
        uint32_t len = (uint32_t)strlen(channels[i].name);

        if (len > sizeof(payload) - 3) len = sizeof(payload) - 3;
        sys_put_le16((uint16_t)i, payload);
        payload[2] = (uint8_t)channels[i].kind;
        memcpy(payload + 3, channels[i].name, len);
        send_message(MSG_IO, payload, len + 3);
    }
}
