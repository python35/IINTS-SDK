//! Auto-generated `#![no_std]` zero-dependency INT8 MCU module (`iints.forecasting.deployment.mcu_export`).
//! Model ID           : `iints-nano-c8-pkpd-fault-kd-v1-int8`
//! Target MCUs        : `thumbv7em-none-eabihf` (nRF52840 / STM32L4), `thumbv8m.main-none-eabihf` (STM32U5), `xtensa-esp32s3-none-elf`
//! Parameters         : `868`
//! Compact INT8 ROM   : `1216` bytes (`1.188 KiB`)
//! Heap Allocations   : `0` (strictly `#![no_std]`, zero `alloc`, zero external crates)
//! Safety Gate        : `CLINICAL_USE = false`, `MEDICAL_DEVICE = false` (pre-clinical research only)

#![allow(clippy::excessive_precision, clippy::needless_range_loop)]

pub const CLINICAL_USE: bool = false;
pub const MEDICAL_DEVICE: bool = false;
pub const MODEL_ID: &str = "iints-nano-c8-pkpd-fault-kd-v1-int8";
pub const N_PARAMETERS: usize = 868;
pub const TOTAL_INT8_ROM_BYTES: usize = 1216;
pub const INPUT_LEN: usize = 12;
pub const RAW_CHANNELS: usize = 7;
pub const N_EXOGENOUS: usize = 6;
pub const FEAT_CHANNELS: usize = 11;
pub const TCN_CHANNELS: usize = 8;
pub const KERNEL_SIZE: usize = 3;
pub const DILATION_B1: usize = 1;
pub const DILATION_B2: usize = 3;
pub const SE_MID: usize = 4;
pub const N_HORIZONS: usize = 4;
pub const HORIZONS_MINUTES: [u16; 4] = [15, 30, 60, 90];

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PkpdState {
    pub ins_x1: f32,
    pub ins_x2: f32,
    pub carb_x1: f32,
    pub carb_x2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct McuForecast {
    pub quantiles_mgdl: [[f32; 3]; 4],
    pub median_mgdl: [f32; 4],
    pub pi90_lower_mgdl: [f32; 4],
    pub pi90_upper_mgdl: [f32; 4],
    pub hypo_prob: [f32; 4],
}

impl Default for McuForecast {
    fn default() -> Self {
        Self {
            quantiles_mgdl: [[120.0; 3]; 4],
            median_mgdl: [120.0; 4],
            pi90_lower_mgdl: [90.0; 4],
            pi90_upper_mgdl: [160.0; 4],
            hypo_prob: [0.0; 4],
        }
    }
}

pub static STEM_W_Q: [i8; 88] = [
      35,   87,   36,   -9,   95, -127,   69,   55,  -14,   -6,    0,   81,   16,  -21,  -21,   58,
      67,  -19, -108,  127,  -43,  -66,  -26,   43,  -14,  -17, -127,    3,   23,   60,   -1,  -53,
     -37,    0, -127,  106,  -91,  110,   64,  -47,   81,  -57,   -7,  -18,   -9, -127,   59,  -72,
     -12,   34,  -20,  -13,   24,  -13,   -9,   59,  -38, -127,  125,  -84,  -20,    7,  -16,   20,
     -24,   -7,   -6,  -92,   -1,  -22,  -67,   13,  -51,  105, -127,   28,  -71,  -16,  127,   47,
       8,   25,  117,  -57,   80,  -37,  -15,  -22,
];

pub static STEM_S: [f32; 8] = [
    9.63592529e-03_f32, 4.39071655e-03_f32, 5.94711304e-03_f32, 3.73268127e-03_f32, 5.22232056e-03_f32, 4.99725342e-03_f32, 4.71878052e-03_f32, 6.48880005e-03_f32,
];

pub static STEM_B: [f32; 8] = [
    8.50585938e-01_f32, 5.23925781e-01_f32, 9.24804688e-01_f32, 5.43945312e-01_f32, 6.24023438e-01_f32, 8.62792969e-01_f32, 7.06054688e-01_f32, 9.83886719e-01_f32,
];

pub static B1_DW1_W_Q: [i8; 24] = [
      42,  -28, -127, -127,  -72,   17,  -27, -127, -110,   49, -127,   52,  -43,    2,  127,   34,
      47, -127, -127,   27,  -59,    2,  -48,  127,
];

pub static B1_DW1_S: [f32; 8] = [
    7.38906860e-03_f32, 6.14166260e-03_f32, 3.35311890e-03_f32, 7.07626343e-03_f32, 9.55963135e-03_f32, 8.10241699e-03_f32, 6.34765625e-03_f32, 6.04629517e-03_f32,
];

pub static B1_DW1_B: [f32; 8] = [
    2.21435547e-01_f32, -3.28613281e-01_f32, 3.74267578e-01_f32, -4.09667969e-01_f32, -5.84960938e-01_f32, -4.12597656e-02_f32, 1.24511719e-02_f32, -6.46484375e-01_f32,
];

pub static B1_PW1_W_Q: [i8; 64] = [
      11,  -67,    0,    4,  -98,  127,  -21,  -19,    8,  -33,   45,  -68,   70,   27,  127,  -15,
     -25,   -4,   15,   90,  127,   67,  -24,  -78,   75, -105,  127,  -52,    0,   32,    4,  -47,
      43,   50,  103,  -70,   65,   49, -127,   88,   -7,   55,  -14,  -22,   87, -100,   15, -127,
     -15,   34,    6, -109,  127,  -62,  -12,   18,   16,  -11,  127,   49,  -56,   16, -122,    2,
];

pub static B1_PW1_S: [f32; 8] = [
    7.98034668e-03_f32, 7.05718994e-03_f32, 7.77053833e-03_f32, 5.30624390e-03_f32, 5.35964966e-03_f32, 6.79779053e-03_f32, 7.70950317e-03_f32, 5.76782227e-03_f32,
];

pub static B1_PW1_B: [f32; 8] = [
    9.64355469e-01_f32, 8.44238281e-01_f32, -1.00708008e-01_f32, 7.64770508e-02_f32, -3.78417969e-02_f32, -2.44506836e-01_f32, 1.06201172e-01_f32, 2.81005859e-01_f32,
];

pub static B1_DW2_W_Q: [i8; 24] = [
    -127,   -8,   13,   87,  -90, -127,  -85,  -90, -127,   94,   70,  127,  -75,  -73, -127,  -38,
     -49, -127,   52, -127,  -40,   69, -127, -117,
];

pub static B1_DW2_S: [f32; 8] = [
    9.81140137e-03_f32, 4.44030762e-03_f32, 8.30078125e-03_f32, 5.16891479e-03_f32, 7.58361816e-03_f32, 9.05609131e-03_f32, 8.39996338e-03_f32, 4.36401367e-03_f32,
];

pub static B1_DW2_B: [f32; 8] = [
    -5.28808594e-01_f32, 3.81103516e-01_f32, 3.56445312e-01_f32, -4.19921875e-02_f32, -4.13818359e-01_f32, -4.63378906e-01_f32, -3.98681641e-01_f32, 3.01513672e-01_f32,
];

pub static B1_PW2_W_Q: [i8; 64] = [
      18,    6,  -36,  127,   16,   -3,   -5,  -45,  -56,   56,   64,  127,  -63,   29,  -41,  -62,
     -28,   87,   36, -109, -127,  -73,  -25,  -34,    3,  -16,  127,   26,   53,  -28,  -48,   12,
      35,    6,  -30,   63,   11, -107, -127,  -29,  127,   73,  -17,    9,  -33,  -31,   64,   33,
      46,   22,   77,  -27,  -93, -127,  -39,   50,   55,   24,  -64,  -13,  -41, -115,   29,  127,
];

pub static B1_PW2_S: [f32; 8] = [
    4.59289551e-03_f32, 2.23541260e-03_f32, 3.78608704e-03_f32, 4.55856323e-03_f32, 4.38308716e-03_f32, 1.14822388e-02_f32, 4.65393066e-03_f32, 5.39398193e-03_f32,
];

pub static B1_PW2_B: [f32; 8] = [
    -4.41894531e-01_f32, 2.75268555e-02_f32, 1.24084473e-01_f32, -8.07495117e-02_f32, 9.75341797e-02_f32, -1.35620117e-01_f32, -1.14624023e-01_f32, -1.38061523e-01_f32,
];

pub static SE1_1_W_Q: [i8; 32] = [
      26,  -87, -118,  -97,   23, -127,   42,  -47,   66,  -26,  -31,  -72,  127,  -61,   -8,   92,
     127,  -81,   81,  -87,  -11,   53,    5, -116, -127,  -13,  -56,   40,  -97,  -40,  -47,  -16,
];

pub static SE1_1_S: [f32; 4] = [
    3.68690491e-03_f32, 6.96563721e-03_f32, 5.43212891e-03_f32, 3.24249268e-03_f32,
];

pub static SE1_1_B: [f32; 4] = [
    1.40014648e-01_f32, -4.08447266e-01_f32, 2.37426758e-01_f32, 1.84570312e-01_f32,
];

pub static SE1_2_W_Q: [i8; 32] = [
     116,    8, -127,   43,    0,  127,   48,  -29,   12,   -2,  127,   46,   55,  127, -116,  -43,
     -36,  -33, -127,  -44,  -96, -127,   36,  -95,  -16,    1,  127,  -13, -110, -127,  -39,  -85,
];

pub static SE1_2_S: [f32; 8] = [
    4.34875488e-03_f32, 1.25350952e-02_f32, 1.25732422e-02_f32, 9.36889648e-03_f32, 6.42013550e-03_f32, 4.25720215e-03_f32, 1.50451660e-02_f32, 1.70516968e-03_f32,
];

pub static SE1_2_B: [f32; 8] = [
    9.10644531e-01_f32, -2.49877930e-01_f32, 9.32617188e-02_f32, 4.28710938e-01_f32, 1.82373047e-01_f32, 8.09570312e-01_f32, -3.66455078e-01_f32, 1.10900879e-01_f32,
];

pub static B2_DW1_W_Q: [i8; 24] = [
     -16,   47, -127, -127,  -79,   30,  127,  101,  -96,   41,  127,   54,   52,  117,  127,   45,
     -23, -127,  118,  127,   45,  -48,  -80, -127,
];

pub static B2_DW1_S: [f32; 8] = [
    7.63702393e-03_f32, 7.41195679e-03_f32, 4.52804565e-03_f32, 9.39941406e-03_f32, 5.85556030e-03_f32, 9.84954834e-03_f32, 6.49642944e-03_f32, 1.23672485e-02_f32,
];

pub static B2_DW1_B: [f32; 8] = [
    -3.35449219e-01_f32, 1.45751953e-01_f32, 4.24072266e-01_f32, -3.52783203e-01_f32, -5.25390625e-01_f32, -1.07604980e-01_f32, -1.36871338e-02_f32, 1.60156250e-01_f32,
];

pub static B2_PW1_W_Q: [i8; 64] = [
     -11,  -18,   -8,  101, -127,   -3,  -21,  -77, -127,  -33,   86,   24, -126, -111,  -96,   68,
      61,   78, -127,   -9,   47,   10,  -80,  124,    4, -127,  -31,   94,   55,   81,    5,  -78,
     -51,  -46,   31,  -16, -127,  -49,   52,  -27,  -11,  -37,  120, -127,   32,  -58,   73,   82,
     -57,   45,  -58, -127,   52,  -24,   17,  -91,  -12,  -31,   77,  -74,    2,  -47,  109, -127,
];

pub static B2_PW1_S: [f32; 8] = [
    6.24084473e-03_f32, 3.88526917e-03_f32, 3.27491760e-03_f32, 6.40869141e-03_f32, 7.98034668e-03_f32, 4.72259521e-03_f32, 4.92477417e-03_f32, 4.71496582e-03_f32,
];

pub static B2_PW1_B: [f32; 8] = [
    -4.26025391e-01_f32, 2.94921875e-01_f32, -4.21142578e-02_f32, -1.07345581e-02_f32, 2.49023438e-02_f32, -1.38671875e-01_f32, -3.29589844e-01_f32, -2.33642578e-01_f32,
];

pub static B2_DW2_W_Q: [i8; 24] = [
      61,   27,  127,   66,   39,  127,  127, -114,  -87,  -49,    3, -127,  -17,    0, -127,   42,
     127,   83,  -55,  -60, -127,   88,   73,  127,
];

pub static B2_DW2_S: [f32; 8] = [
    6.67190552e-03_f32, 6.12640381e-03_f32, 2.75421143e-03_f32, 7.68661499e-03_f32, 6.16836548e-03_f32, 5.45883179e-03_f32, 9.17053223e-03_f32, 5.89370728e-03_f32,
];

pub static B2_DW2_B: [f32; 8] = [
    -1.52099609e-01_f32, 2.48779297e-01_f32, -7.91015625e-01_f32, 6.01562500e-01_f32, -2.06787109e-01_f32, -2.80914307e-02_f32, -6.45141602e-02_f32, -2.42675781e-01_f32,
];

pub static B2_PW2_W_Q: [i8; 64] = [
    -116,  -17,  120,  -60,   48,   36, -127,  -38,  109, -125,  -35, -127,  -97,   33,   70,    7,
     -90,  127,  -11,  -13,   -4,  -11,   23,   -2,   49,  -18,   24,  -93,  -23,   21,  127,  103,
      34,  -27,  -78,   20,   -7,  127,  -42,  -26,   52,   31,  -15,   47, -127,  -92,   79,   36,
     -17,   -5,   15,  -74,   39,  127,    1,   17, -101,   44,  -22,  -12,   -4,  -41,   19,  127,
];

pub static B2_PW2_S: [f32; 8] = [
    4.06265259e-03_f32, 4.90951538e-03_f32, 4.76455688e-03_f32, 8.79669189e-03_f32, 7.75146484e-03_f32, 4.29153442e-03_f32, 6.45446777e-03_f32, 5.46264648e-03_f32,
];

pub static B2_PW2_B: [f32; 8] = [
    -2.19604492e-01_f32, 2.84912109e-01_f32, -1.46484375e-01_f32, -6.80175781e-01_f32, 3.20800781e-01_f32, -1.83227539e-01_f32, 3.04870605e-02_f32, -2.84912109e-01_f32,
];

pub static SE2_1_W_Q: [i8; 32] = [
    -127,   12,   88,   32,  -71,   42,   49,  -18,   95,  -53,  100,   -4,  -29,  127,   50,  -18,
     -48, -127,  -93,  -31,   75,  101,   58,  -89,  -21,   60,  103,  -33,  -69, -127,   -9,   79,
];

pub static SE2_1_S: [f32; 4] = [
    6.73294067e-03_f32, 6.01959229e-03_f32, 2.78854370e-03_f32, 9.06372070e-03_f32,
];

pub static SE2_1_B: [f32; 4] = [
    2.32788086e-01_f32, 2.04345703e-01_f32, -3.56201172e-01_f32, 5.17883301e-02_f32,
];

pub static SE2_2_W_Q: [i8; 32] = [
    -127,   -4,   -1,  -27,  -80,   18,  -61, -127, -127,   83,  -18,  -81, -104,  101,  -39, -127,
     -42,   -4,   27, -127,   24, -127,   25,  -16,   40, -127,   38,   -1,  127,  126,   17,  -43,
];

pub static SE2_2_S: [f32; 8] = [
    1.46484375e-02_f32, 4.40979004e-03_f32, 7.83538818e-03_f32, 9.81903076e-03_f32, 1.65405273e-02_f32, 5.56945801e-03_f32, 1.10473633e-02_f32, 5.65719604e-03_f32,
];

pub static SE2_2_B: [f32; 8] = [
    4.19921875e-01_f32, 7.88574219e-02_f32, 5.44433594e-02_f32, -8.88824463e-03_f32, -2.44384766e-01_f32, 6.93359375e-01_f32, -3.91845703e-02_f32, 1.50268555e-01_f32,
];

pub static HEAD_W_Q: [i8; 192] = [
      59,   18,  -45,   14,   16,   81,  -15,   24,  -86,   40,    5,   74,  -95, -127,   -4,   60,
       5,   31,   18,  -34,  -13,  114,    1,   54, -127,  -44,   25,   -1,   36,  101,  -95,   56,
      38,   12,  -28,  -38,   28,   39,   -8,    1, -109,   63,   76,   87, -114, -127,    4,  114,
      63,   34,  -45,   27,   22,   64,   -4,   35, -113,   67,  -24,   86, -127,  -97,  -46,   71,
      13,   25,   38,  -25,  -15,   38,   13,   54, -127,  -85,   25,    3,   24,  119,  -92,   61,
      24,   -1,   22,  -33,   11,   14,  -20,  -29,  -82,   62,   67,   85, -127,  -92,   29,   94,
      39,   30,  -19,   18,   16,   10,   19,   19,  -77,   67,  -26,   44, -127,  -19,  -62,   49,
      14,   -5,   61,  -22,  -14,  -20,   22,   17,  -98, -118,   41,    5,  -30,  127,  -42,   63,
       6,    5,   59,  -38,   -3,  -17,    2,  -41,  -37,   62,   17,   95, -127,  -47,   40,   65,
      28,   29,  -15,    6,    5,  -11,   36,   11,  -51,   38,  -11,   32, -127,    9,  -56,   29,
       2,  -18,   64,  -29,  -13,  -35,   21,   -5,  -57, -127,   37,   18,  -60,  107,   -2,   46,
       9,   13,   81,  -45,    0,  -19,   14,  -53,  -32,   96,  -27,   93, -127,  -56,   40,   63,
];

pub static HEAD_S: [f32; 12] = [
    6.95419312e-03_f32, 7.23266602e-03_f32, 5.71823120e-03_f32, 5.20324707e-03_f32, 5.83648682e-03_f32, 6.18743896e-03_f32, 6.71768188e-03_f32, 5.20706177e-03_f32,
    5.47409058e-03_f32, 8.18634033e-03_f32, 5.66482544e-03_f32, 4.00543213e-03_f32,
];

pub static HEAD_B: [f32; 12] = [
    -2.28271484e-01_f32, -2.41943359e-01_f32, -3.30566406e-01_f32, -2.72216797e-01_f32, -2.22290039e-01_f32, -2.66845703e-01_f32, -2.32543945e-01_f32, -1.33544922e-01_f32,
    4.90417480e-02_f32, -5.30395508e-02_f32, 2.96630859e-02_f32, 2.02758789e-01_f32,
];

pub static DELTA_SCALES: [f32; 4] = [
    1.43574914e+01_f32, 2.45378876e+01_f32, 3.98853675e+01_f32, 5.10528769e+01_f32,
];

pub static EXO_MEAN: [f32; 6] = [
    2.40021999e+00_f32, 1.07033114e-01_f32, 1.00105195e+01_f32, 6.09199413e-01_f32, -1.35827563e-02_f32, 2.17431567e-02_f32,
];

pub static EXO_STD: [f32; 6] = [
    3.69552397e+00_f32, 1.48188838e-01_f32, 1.92100968e+01_f32, 1.03897184e+00_f32, 6.99513128e-01_f32, 7.14159735e-01_f32,
];

pub static CQR_LO: [f32; 4] = [
    9.59675665e+00_f32, 1.19211961e+01_f32, 1.58803146e+01_f32, 1.80692634e+01_f32,
];

pub static CQR_HI: [f32; 4] = [
    -1.48985199e+00_f32, -1.93171756e+00_f32, -4.21031498e+00_f32, -5.08991287e+00_f32,
];

// -----------------------------------------------------------------------------
// Pure `core` IEEE-754 `f32` elementary math micro-kernel (zero `std` / `libm`)
// -----------------------------------------------------------------------------
#[inline(always)]
fn clamp_f32(x: f32, lo: f32, hi: f32) -> f32 {
    if x < lo { lo } else if x > hi { hi } else { x }
}

#[inline(always)]
fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
}

#[inline(always)]
fn relu_f32(x: f32) -> f32 {
    if x > 0.0 { x } else { 0.0 }
}

#[inline]
pub fn exp_f32(x: f32) -> f32 {
    let xc = clamp_f32(x, -87.3_f32, 88.3_f32);
    const INV_LN2: f32 = 1.44269504_f32;
    const LN2_HI: f32 = 0.69314575_f32;
    const LN2_LO: f32 = 1.42860677e-6_f32;
    let kf = if xc >= 0.0 { (xc * INV_LN2 + 0.5) as i32 } else { (xc * INV_LN2 - 0.5) as i32 };
    let r = (xc - (kf as f32) * LN2_HI) - (kf as f32) * LN2_LO;
    let r2 = r * r;
    let poly = 1.0 + r + r2 * (0.5 + r * (0.16666667 + r * (0.041666668 + r * (0.008333334 + r * 0.0013888889))));
    let scale = f32::from_bits(((kf + 127) as u32) << 23);
    poly * scale
}

#[inline]
pub fn ln_f32(x: f32) -> f32 {
    let xc = if x > 1.0e-30_f32 { x } else { 1.0e-30_f32 };
    let bits = xc.to_bits();
    let mut e = ((bits >> 23) as i32) - 127;
    let mut m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
    if m > 1.41421356_f32 {
        m *= 0.5_f32;
        e += 1;
    }
    let u = (m - 1.0_f32) / (m + 1.0_f32);
    let u2 = u * u;
    let ln_m = 2.0_f32 * u * (1.0 + u2 * (0.33333334 + u2 * (0.2 + u2 * (0.14285715 + u2 * 0.11111111))));
    (e as f32) * 0.69314718_f32 + ln_m
}

#[inline]
pub fn pow_pos_f32(x: f32, p: f32) -> f32 {
    exp_f32(p * ln_f32(x))
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    let ax = abs_f32(x);
    ln_f32(1.0_f32 + exp_f32(-ax)) + if x > 0.0_f32 { x } else { 0.0_f32 }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0_f32 {
        1.0_f32 / (1.0_f32 + exp_f32(-x))
    } else {
        let ez = exp_f32(x);
        ez / (1.0_f32 + ez)
    }
}

#[inline]
pub fn sin_cos_day_f32(minute_of_day: u16) -> (f32, f32) {
    const TWO_PI: f32 = 6.283185307_f32;
    const PI: f32 = 3.141592654_f32;
    const HALF_PI: f32 = 1.570796327_f32;
    let mut a = TWO_PI * ((minute_of_day % 1440) as f32 / 1440.0_f32);
    if a > PI {
        a -= TWO_PI;
    }
    let (xr, cos_sign) = if a > HALF_PI {
        (PI - a, -1.0_f32)
    } else if a < -HALF_PI {
        (-PI - a, -1.0_f32)
    } else {
        (a, 1.0_f32)
    };
    let x2 = xr * xr;
    let s = xr * (1.0 - x2 * (0.16666667 - x2 * (0.008333334 - x2 * 0.0001984127)));
    let c = cos_sign * (1.0 - x2 * (0.5 - x2 * (0.041666668 - x2 * (0.0013888889 - x2 * 0.000024801587))));
    (clamp_f32(s, -1.0, 1.0), clamp_f32(c, -1.0, 1.0))
}

/// Exact 16-byte discrete-time 2-compartment Hovorka/Wilinska PK/PD update (5-min tick).
#[inline]
pub fn pkpd_step(
    state: &mut PkpdState,
    active_basal_u_hr: f32,
    bolus_u_5m: f32,
    meal_carbs_g_5m: f32,
    minute_of_day: u16,
) -> [f32; 6] {
    let u_ins = (active_basal_u_hr - 8.50000000e-01_f32) * (5.0_f32 / 60.0_f32) + bolus_u_5m;
    let (pi1, pi2) = (state.ins_x1, state.ins_x2);
    state.ins_x1 = 9.13100716e-01_f32 * pi1 + u_ins;
    state.ins_x2 = 9.13100716e-01_f32 * (pi2 + pi1);

    let (pc1, pc2) = (state.carb_x1, state.carb_x2);
    state.carb_x1 = 8.82496903e-01_f32 * pc1 + meal_carbs_g_5m;
    state.carb_x2 = 8.82496903e-01_f32 * (pc2 + pc1);

    let (s_day, c_day) = sin_cos_day_f32(minute_of_day);
    [
        state.ins_x1 + 9.09090909e-02_f32 * state.ins_x2,
        8.26446281e-03_f32 * state.ins_x2,
        state.carb_x1 + 1.25000000e-01_f32 * state.carb_x2,
        1.56250000e-02_f32 * state.carb_x2,
        s_day,
        c_day,
    ]
}

/// Causal `NaN`/out-of-range LOCF & single-step slew guard (zero heap).
pub fn sanitize_cgm_window(raw_cgm: &[f32; INPUT_LEN], max_step_jump_mgdl: f32) -> ([f32; INPUT_LEN], usize) {
    let mut out = [120.0_f32; INPUT_LEN];
    let mut imputed = 0usize;
    let mut last_valid = 120.0_f32;
    for i in 0..INPUT_LEN {
        let g = raw_cgm[i];
        if g.is_finite() && (20.0..=600.0).contains(&g) {
            last_valid = g;
            break;
        }
    }
    for i in 0..INPUT_LEN {
        let mut g = raw_cgm[i];
        if !g.is_finite() || !(20.0..=600.0).contains(&g) {
            g = last_valid;
            imputed += 1;
        } else if i > 0 && max_step_jump_mgdl > 0.0 {
            let diff = g - last_valid;
            if diff > max_step_jump_mgdl {
                g = last_valid + max_step_jump_mgdl;
            } else if diff < -max_step_jump_mgdl {
                g = last_valid - max_step_jump_mgdl;
            }
        }
        let gc = clamp_f32(g, 20.0, 600.0);
        out[i] = gc;
        last_valid = gc;
    }
    (out, imputed)
}

fn pw_conv1d_int8(
    x: &[f32],
    c_in: usize,
    c_out: usize,
    w_q: &[i8],
    w_s: &[f32],
    b: &[f32],
    apply_relu: bool,
    out: &mut [f32],
) {
    for o in 0..c_out {
        let row_off = o * c_in;
        let sc = w_s[o];
        let bo = b[o];
        for t in 0..INPUT_LEN {
            let mut acc = 0.0_f32;
            for c in 0..c_in {
                acc += x[c * INPUT_LEN + t] * (w_q[row_off + c] as f32);
            }
            let val = acc * sc + bo;
            out[o * INPUT_LEN + t] = if apply_relu { relu_f32(val) } else { val };
        }
    }
}

fn dw_causal_conv1d_int8(
    x: &[f32],
    w_q: &[i8],
    w_s: &[f32],
    b: &[f32],
    dilation: usize,
    out: &mut [f32],
) {
    for c in 0..TCN_CHANNELS {
        let wc_off = c * KERNEL_SIZE;
        let sc = w_s[c];
        let bc = b[c];
        for t in 0..INPUT_LEN {
            let mut acc = 0.0_f32;
            for k in 0..KERNEL_SIZE {
                let lag = (KERNEL_SIZE - 1 - k) * dilation;
                if t >= lag {
                    acc += x[c * INPUT_LEN + (t - lag)] * (w_q[wc_off + k] as f32);
                }
            }
            out[c * INPUT_LEN + t] = acc * sc + bc;
        }
    }
}

fn se_gate_int8(
    h_pre: &[f32],
    w1_q: &[i8], s1: &[f32], b1: &[f32],
    w2_q: &[i8], s2: &[f32], b2: &[f32],
    h_out: &mut [f32],
) {
    let mut gap = [0.0_f32; TCN_CHANNELS];
    let mut mid = [0.0_f32; SE_MID];
    let inv_len = 1.0_f32 / (INPUT_LEN as f32);
    for c in 0..TCN_CHANNELS {
        let mut s = 0.0_f32;
        for t in 0..INPUT_LEN {
            s += h_pre[c * INPUT_LEN + t];
        }
        gap[c] = s * inv_len;
    }
    for m in 0..SE_MID {
        let mut acc = 0.0_f32;
        let off = m * TCN_CHANNELS;
        for c in 0..TCN_CHANNELS {
            acc += gap[c] * (w1_q[off + c] as f32);
        }
        mid[m] = relu_f32(acc * s1[m] + b1[m]);
    }
    for c in 0..TCN_CHANNELS {
        let mut acc = 0.0_f32;
        let off = c * SE_MID;
        for m in 0..SE_MID {
            acc += mid[m] * (w2_q[off + m] as f32);
        }
        let gate = sigmoid_f32(acc * s2[c] + b2[c]);
        for t in 0..INPUT_LEN {
            h_out[c * INPUT_LEN + t] = h_pre[c * INPUT_LEN + t] * gate;
        }
    }
}

#[inline]
pub fn hypo_prob_from_3q(q05: f32, q50: f32, q95: f32, thr: f32) -> f32 {
    let p = if thr <= q05 {
        let mut sc = (q50 - q05) / 0.45_f32 * 0.05_f32;
        if sc < 2.0_f32 { sc = 2.0_f32; }
        0.05_f32 * exp_f32(clamp_f32((thr - q05) / sc, -50.0, 0.0))
    } else if thr >= q95 {
        let mut sc = (q95 - q50) / 0.45_f32 * 0.05_f32;
        if sc < 2.0_f32 { sc = 2.0_f32; }
        1.0_f32 - 0.05_f32 * exp_f32(clamp_f32(-(thr - q95) / sc, -50.0, 0.0))
    } else if thr <= q50 {
        let denom = if (q50 - q05) > 1.0e-6_f32 { q50 - q05 } else { 1.0e-6_f32 };
        0.05_f32 + clamp_f32((thr - q05) / denom, 0.0, 1.0) * 0.45_f32
    } else {
        let denom = if (q95 - q50) > 1.0e-6_f32 { q95 - q50 } else { 1.0e-6_f32 };
        0.50_f32 + clamp_f32((thr - q50) / denom, 0.0, 1.0) * 0.45_f32
    };
    clamp_f32(p, 0.0, 1.0)
}

/// Single-pass 12-output multi-horizon INT8 inference (`[Q05, Q50, Q95]` x 4 horizons) in stack SRAM.
pub fn predict_standardized_window(window: &[[f32; RAW_CHANNELS]; INPUT_LEN]) -> McuForecast {
    let mut z = [0.0_f32; FEAT_CHANNELS * INPUT_LEN];
    let mut h0 = [0.0_f32; TCN_CHANNELS * INPUT_LEN];
    let mut ua = [0.0_f32; TCN_CHANNELS * INPUT_LEN];
    let mut ub = [0.0_f32; TCN_CHANNELS * INPUT_LEN];
    let mut h1 = [0.0_f32; TCN_CHANNELS * INPUT_LEN];
    let mut h2 = [0.0_f32; TCN_CHANNELS * INPUT_LEN];
    let mut feat = [0.0_f32; 2 * TCN_CHANNELS];

    const MEAN_G: f32 = 1.57495598e+02_f32;
    const STD_G: f32 = 6.01484770e+01_f32;
    const S_STEP: f32 = 5.69534318e+00_f32;

    for t in 0..INPUT_LEN {
        let gt = window[t][0];
        let gc = clamp_f32(gt, 20.0, 600.0);
        let v1 = if t >= 1 { (gt - window[t - 1][0]) / S_STEP } else { 0.0 };
        let v3 = if t >= 3 {
            (gt - window[t - 3][0]) / (3.0 * S_STEP)
        } else if INPUT_LEN <= 3 && t >= 1 {
            v1
        } else {
            0.0
        };
        let acc = if t >= 2 {
            (gt - 2.0 * window[t - 1][0] + window[t - 2][0]) / S_STEP
        } else {
            0.0
        };
        let kov = 0.5_f32 * 1.50900000e+00_f32
            * (pow_pos_f32(ln_f32(gc), 1.08400000e+00_f32) - 5.38100000e+00_f32);

        z[0 * INPUT_LEN + t] = (gt - MEAN_G) / STD_G;
        z[1 * INPUT_LEN + t] = v1;
        z[2 * INPUT_LEN + t] = v3;
        z[3 * INPUT_LEN + t] = acc;
        z[4 * INPUT_LEN + t] = kov;
        for e in 0..N_EXOGENOUS {
            z[(5 + e) * INPUT_LEN + t] = window[t][1 + e];
        }
    }

    pw_conv1d_int8(&z, FEAT_CHANNELS, TCN_CHANNELS, &STEM_W_Q, &STEM_S, &STEM_B, true, &mut h0);
    dw_causal_conv1d_int8(&h0, &B1_DW1_W_Q, &B1_DW1_S, &B1_DW1_B, DILATION_B1, &mut ua);
    pw_conv1d_int8(&ua, TCN_CHANNELS, TCN_CHANNELS, &B1_PW1_W_Q, &B1_PW1_S, &B1_PW1_B, true, &mut ub);
    dw_causal_conv1d_int8(&ub, &B1_DW2_W_Q, &B1_DW2_S, &B1_DW2_B, DILATION_B1, &mut ua);
    pw_conv1d_int8(&ua, TCN_CHANNELS, TCN_CHANNELS, &B1_PW2_W_Q, &B1_PW2_S, &B1_PW2_B, false, &mut ub);
    for i in 0..(TCN_CHANNELS * INPUT_LEN) {
        ua[i] = relu_f32(ub[i] + h0[i]);
    }
    se_gate_int8(&ua, &SE1_1_W_Q, &SE1_1_S, &SE1_1_B, &SE1_2_W_Q, &SE1_2_S, &SE1_2_B, &mut h1);

    dw_causal_conv1d_int8(&h1, &B2_DW1_W_Q, &B2_DW1_S, &B2_DW1_B, DILATION_B2, &mut ua);
    pw_conv1d_int8(&ua, TCN_CHANNELS, TCN_CHANNELS, &B2_PW1_W_Q, &B2_PW1_S, &B2_PW1_B, true, &mut ub);
    dw_causal_conv1d_int8(&ub, &B2_DW2_W_Q, &B2_DW2_S, &B2_DW2_B, DILATION_B2, &mut ua);
    pw_conv1d_int8(&ua, TCN_CHANNELS, TCN_CHANNELS, &B2_PW2_W_Q, &B2_PW2_S, &B2_PW2_B, false, &mut ub);
    for i in 0..(TCN_CHANNELS * INPUT_LEN) {
        ua[i] = relu_f32(ub[i] + h1[i]);
    }
    se_gate_int8(&ua, &SE2_1_W_Q, &SE2_1_S, &SE2_1_B, &SE2_2_W_Q, &SE2_2_S, &SE2_2_B, &mut h2);

    for c in 0..TCN_CHANNELS {
        feat[c] = h1[c * INPUT_LEN + (INPUT_LEN - 1)];
        feat[TCN_CHANNELS + c] = h2[c * INPUT_LEN + (INPUT_LEN - 1)];
    }

    let last_g = window[INPUT_LEN - 1][0];
    let mut out = McuForecast::default();
    for h in 0..N_HORIZONS {
        let mut raw3 = [0.0_f32; 3];
        for q in 0..3 {
            let row = 3 * h + q;
            let off = row * (2 * TCN_CHANNELS);
            let mut acc = 0.0_f32;
            for f in 0..(2 * TCN_CHANNELS) {
                acc += feat[f] * (HEAD_W_Q[off + f] as f32);
            }
            raw3[q] = acc * HEAD_S[row] + HEAD_B[row];
        }
        let d_med = raw3[1];
        let d_lo = d_med - softplus_f32(raw3[0]) - 1.0e-3_f32;
        let d_hi = d_med + softplus_f32(raw3[2]) + 1.0e-3_f32;
        let dsc = DELTA_SCALES[h];

        let q05 = clamp_f32(last_g + d_lo * dsc, 20.0, 600.0);
        let q50 = clamp_f32(last_g + d_med * dsc, 20.0, 600.0);
        let q95 = clamp_f32(last_g + d_hi * dsc, 20.0, 600.0);

        out.quantiles_mgdl[h] = [q05, q50, q95];
        out.median_mgdl[h] = q50;
        out.pi90_lower_mgdl[h] = clamp_f32(q05 - CQR_LO[h], 20.0, q50);
        out.pi90_upper_mgdl[h] = clamp_f32(q95 + CQR_HI[h], q50, 600.0);
        out.hypo_prob[h] = hypo_prob_from_3q(q05, q50, q95, 70.0);
    }
    out
}

/// Wrapper accepting unstandardized physical channels `[cgm_mgdl, iob_u, ins_act, cob_g, carb_ra, sin, cos]`.
pub fn predict_physical_window(raw_window: &[[f32; RAW_CHANNELS]; INPUT_LEN]) -> McuForecast {
    let mut std_win = [[0.0_f32; RAW_CHANNELS]; INPUT_LEN];
    for t in 0..INPUT_LEN {
        std_win[t][0] = raw_window[t][0];
        for e in 0..N_EXOGENOUS {
            std_win[t][1 + e] = (raw_window[t][1 + e] - EXO_MEAN[e]) / EXO_STD[e];
        }
    }
    predict_standardized_window(&std_win)
}
