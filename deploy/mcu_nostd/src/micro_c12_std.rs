//! Auto-generated `#![no_std]` zero-dependency INT8 MCU module (`iints.forecasting.deployment.mcu_export`).
//! Model ID           : `iints-micro-c12-pkpd-std-v1-int8`
//! Target MCUs        : `thumbv7em-none-eabihf` (nRF52840 / STM32L4), `thumbv8m.main-none-eabihf` (STM32U5), `xtensa-esp32s3-none-elf`
//! Parameters         : `1484`
//! Compact INT8 ROM   : `1964` bytes (`1.918 KiB`)
//! Heap Allocations   : `0` (strictly `#![no_std]`, zero `alloc`, zero external crates)
//! Safety Gate        : `CLINICAL_USE = false`, `MEDICAL_DEVICE = false` (pre-clinical research only)

#![allow(clippy::excessive_precision, clippy::needless_range_loop)]

pub const CLINICAL_USE: bool = false;
pub const MEDICAL_DEVICE: bool = false;
pub const MODEL_ID: &str = "iints-micro-c12-pkpd-std-v1-int8";
pub const N_PARAMETERS: usize = 1484;
pub const TOTAL_INT8_ROM_BYTES: usize = 1964;
pub const INPUT_LEN: usize = 12;
pub const RAW_CHANNELS: usize = 7;
pub const N_EXOGENOUS: usize = 6;
pub const FEAT_CHANNELS: usize = 11;
pub const TCN_CHANNELS: usize = 12;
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

pub static STEM_W_Q: [i8; 132] = [
      22,  126,  -39,   28,  -75,   -8,  -11,   73,  -83, -127,   50,   53,  127,  103,   10,   60,
      31,   -8,  -73,   56,   32,    9,   23,   89,   13,  -23,  -58, -125,  127,  -14,    5,  -72,
      27,  -43, -127,   40,  -37,  123,   80,   14,  -47,   46,  -18,   -6,   27, -127,   49,  -52,
      -2,   26,  -86,   -7,   43,   11,   -8,  -18,   91,  -47,   10,   73,  -39,   34,   57, -127,
      35,  -26,  -53,  -14,  -56,  -13,   34,  -23,  -31, -127,   35,   33,  -50,    6,   35,  127,
     -11,  -53,    6,   22,  104,  -19,   56,  -86,  -60,  127,  -12,  127,    9,   43,    3,   12,
      26,  -42,  -24,  -28,  -43,  -12,    5, -127,   45,  -32,    3,  -25,  -31,  -29,  127,  -32,
       9,   12,   39,  116,  -36,  -98,   48,  -81,  -71,   22,  -19,   26,   17,  -57, -127,  -35,
      10,   28,   17,   21,
];

pub static STEM_S: [f32; 12] = [
    3.68309021e-03_f32, 4.06265259e-03_f32, 4.42123413e-03_f32, 3.41606140e-03_f32, 5.64956665e-03_f32, 4.53186035e-03_f32, 6.42395020e-03_f32, 4.50515747e-03_f32,
    3.53813171e-03_f32, 8.20159912e-03_f32, 2.77328491e-03_f32, 7.33947754e-03_f32,
];

pub static STEM_B: [f32; 12] = [
    9.28497314e-03_f32, 1.01757812e+00_f32, 9.64355469e-02_f32, 3.80371094e-01_f32, -1.06567383e-01_f32, 2.68859863e-02_f32, 1.76269531e-01_f32, 1.68579102e-01_f32,
    5.47363281e-01_f32, 2.03002930e-01_f32, 4.20166016e-01_f32, 5.94787598e-02_f32,
];

pub static B1_DW1_W_Q: [i8; 36] = [
      42,  109,  127,   45,   25, -127,  -54, -127,  -84,  -31,   46, -127,   43,  127,   83,   33,
     127,  114,  -56, -127,   19,   56,  -10,  127,  -66, -127,  -63, -127,   11, -121, -127,  -55,
     -46,   70,  123, -127,
];

pub static B1_DW1_S: [f32; 12] = [
    3.84712219e-03_f32, 7.78579712e-03_f32, 4.19235229e-03_f32, 8.13293457e-03_f32, 6.65664673e-03_f32, 7.16018677e-03_f32, 4.73403931e-03_f32, 3.31687927e-03_f32,
    4.19235229e-03_f32, 3.25775146e-03_f32, 4.15039062e-03_f32, 4.65774536e-03_f32,
];

pub static B1_DW1_B: [f32; 12] = [
    1.11389160e-02_f32, 6.81640625e-01_f32, 2.47924805e-01_f32, -2.46215820e-01_f32, 2.70019531e-01_f32, 4.27856445e-02_f32, 3.96728516e-01_f32, -2.48901367e-01_f32,
    1.42440796e-02_f32, 1.81274414e-01_f32, -1.62231445e-01_f32, -6.77490234e-02_f32,
];

pub static B1_PW1_W_Q: [i8; 144] = [
      72,   89, -127,  -35,   44,   59,   10,   48,  -51,  -17,   23,   76,  -14,  -34,  -79, -127,
     -21,   71,  -22,   76,  -76,  -18,  -95, -120,  -22,   37,  -64,   21,   27,   29,  -13,   18,
       1,    6,  -43, -127,   25, -127,   32,   66,   16,    6,  -37,  -78,    6,   -2,   -8,  -55,
      54, -127,   13,  -24,   58,   -4,  -67,  -24,   35,  -10,    9,  -29,  -15,    9,    9,  -38,
      59,   21,   46,   26,   27, -127,   98,   20,   78,  127,  -10,  -46,   49, -114,   27,  -37,
     125,   52,   13,  -57,  -74,   56,   64, -127,   59,  -96,  -50,  -62,   50,  -35,  -38,   91,
     -13,  -16,   10, -101,  -55, -103, -127,   34,  -41,   20,    1,  -19,   61,    0,  104,  127,
      34,   40,   96,   79,  -47,  -84,   70,  -13,   44,  -31,  127,  -44,   31,   29,  -51,   -8,
     -29,  -30,   19,  -38,    7, -127,   15,  -19,   -5,    6,   -4,    2,  -18,  -27,   38,  -35,
];

pub static B1_PW1_S: [f32; 12] = [
    6.29043579e-03_f32, 3.69071960e-03_f32, 9.22393799e-03_f32, 7.94219971e-03_f32, 5.26046753e-03_f32, 5.68771362e-03_f32, 3.76510620e-03_f32, 3.92532349e-03_f32,
    5.01251221e-03_f32, 5.73348999e-03_f32, 6.79016113e-03_f32, 8.60595703e-03_f32,
];

pub static B1_PW1_B: [f32; 12] = [
    -1.53808594e-01_f32, 1.06018066e-01_f32, -9.27734375e-02_f32, -3.49609375e-01_f32, -3.03192139e-02_f32, -1.36474609e-01_f32, 2.31933594e-01_f32, -1.83715820e-02_f32,
    -3.65722656e-01_f32, -1.20849609e-01_f32, 3.26904297e-01_f32, 3.33740234e-01_f32,
];

pub static B1_DW2_W_Q: [i8; 36] = [
      25,  119,  127,   41,  127,  107, -127,  -42,  -32,   54,   57,  127,  -78,  -94, -127,   87,
      81,  127,  -30,  -96, -127,   59,  106,  127,  -94,  -97, -127,   62,   55,  127,  125, -127,
     109,   27,   48,  127,
];

pub static B1_DW2_S: [f32; 12] = [
    4.32968140e-03_f32, 5.03158569e-03_f32, 6.90841675e-03_f32, 9.19342041e-03_f32, 6.74057007e-03_f32, 7.15637207e-03_f32, 6.94274902e-03_f32, 4.92095947e-03_f32,
    8.49914551e-03_f32, 8.25500488e-03_f32, 4.12750244e-03_f32, 8.72039795e-03_f32,
];

pub static B1_DW2_B: [f32; 12] = [
    -1.48086548e-02_f32, 4.67285156e-01_f32, -4.39208984e-01_f32, -1.50512695e-01_f32, 4.16748047e-01_f32, -8.74023438e-02_f32, -2.29125977e-01_f32, -3.08349609e-01_f32,
    2.90039062e-01_f32, 1.91162109e-01_f32, 1.82983398e-01_f32, -3.07128906e-01_f32,
];

pub static B1_PW2_W_Q: [i8; 144] = [
      74,   -7,  -25,   26,  -59,   -5, -127,  -17,   77,   28,  -59,   47,    0,  -11,  -45, -127,
     -16,   21,   50,   74,  -26,   72,  -78,   22,   -8,   -6,  -54,  -14,  101, -127,  -30,  -77,
      66,    9,   38,  -46,  -55,   57,  -73,   89,  -80,   32,  -69,  127,   40,   96,   19,  -10,
      13,  -54,  -50,   25,   83, -127,  -26,    1,  -45,  -22,    9,  121,   28,   41,  -18,   22,
     -93,  127,   -5,  -17,   13,  -46,  -49,   27,   -3,   40,   65,   35,  -21, -127,  -16,   24,
      60,  -17,   18,   -8,   79,  -27,  -38, -127,  -52,   58,   21,   89,   16,   11,  -31,   37,
      71,  -12,  -19,  -43,   -8,    9,    6,   10,   16,  -33,  -11,  127,  105,   97,  -76,  -59,
      48,   18,   47,  -63,  -84, -127,  -65,   20,  127,  -46,    7,  -67,   22,  -48,  -35,  -11,
      70,  -11,   55,  -11,   43,   23,   -2,  -49,   43,  127,  -49,   34,  -58,  -10,    3,   32,
];

pub static B1_PW2_S: [f32; 12] = [
    5.70678711e-03_f32, 3.85475159e-03_f32, 5.80978394e-03_f32, 3.95202637e-03_f32, 3.31878662e-03_f32, 8.30078125e-03_f32, 6.34002686e-03_f32, 6.75964355e-03_f32,
    4.80270386e-03_f32, 3.99017334e-03_f32, 3.43894958e-03_f32, 4.36782837e-03_f32,
];

pub static B1_PW2_B: [f32; 12] = [
    -1.03759766e-01_f32, -1.73828125e-01_f32, 7.96508789e-02_f32, 1.73339844e-01_f32, 3.37646484e-01_f32, 4.08630371e-02_f32, 1.96166992e-01_f32, -2.16369629e-02_f32,
    8.93554688e-02_f32, -5.08728027e-02_f32, 3.78723145e-02_f32, 2.85888672e-01_f32,
];

pub static SE1_1_W_Q: [i8; 48] = [
    -123,  -19, -127,  -53,  -58,  104,   24,  -45,    6,  -64,   38,   48,   -8,   39,   76,   19,
      69,   10,   74,   27, -127,  -27,  -37,   86,  114,  -41,  -36,   82,   23,   18,   30,  127,
       5,   64,   81,   11,  -15,   13,   -8, -127,   62,  -61,  -70,   32,  -70,  -62,  -45,  -51,
];

pub static SE1_1_S: [f32; 4] = [
    1.98554993e-03_f32, 4.59289551e-03_f32, 5.72204590e-03_f32, 2.13623047e-03_f32,
];

pub static SE1_1_B: [f32; 4] = [
    -1.60644531e-01_f32, 2.18261719e-01_f32, 2.39135742e-01_f32, -2.33398438e-01_f32,
];

pub static SE1_2_W_Q: [i8; 48] = [
    -127,   77,  -19,  108,  -59,  -58,  127,   44, -127,  -28, -119,  -82,   75,    5,  127,  -70,
      26,   90,  127,  -52,  -44,   20,   19,  127,   65,  127,   38,  -17,  -60,  127,  -76,   14,
     -98,  -23,  127,  106,   30,   48,  127,  -31,  -57,  -22,  127,    0,  -22,    5,   37, -127,
];

pub static SE1_2_S: [f32; 12] = [
    2.54440308e-03_f32, 6.24465942e-03_f32, 3.86810303e-03_f32, 4.19998169e-03_f32, 4.16564941e-03_f32, 3.73458862e-03_f32, 3.22151184e-03_f32, 7.25936890e-03_f32,
    1.74331665e-03_f32, 2.35176086e-03_f32, 5.78689575e-03_f32, 3.31306458e-03_f32,
];

pub static SE1_2_B: [f32; 12] = [
    -2.50732422e-01_f32, 5.63964844e-01_f32, 6.14746094e-01_f32, 6.06445312e-01_f32, -4.35180664e-02_f32, 4.58740234e-01_f32, -1.68457031e-01_f32, 3.42285156e-01_f32,
    4.84375000e-01_f32, 5.36621094e-01_f32, 4.58740234e-01_f32, 5.36621094e-01_f32,
];

pub static B2_DW1_W_Q: [i8; 36] = [
    -127,  -14,  -97,   19,  105,  127,   43,  127,  113,   25,   11, -127,  -18,  -68, -127, -127,
     -98, -106,  -43, -127,  -90,   10,  127,   41,  -12,  -47, -127,  -27,   -5, -127,   31,  127,
      73,  -32, -127,  -40,
];

pub static B2_DW1_S: [f32; 12] = [
    6.77108765e-03_f32, 6.67190552e-03_f32, 6.22558594e-03_f32, 7.96508789e-03_f32, 3.89480591e-03_f32, 5.20324707e-03_f32, 7.94219971e-03_f32, 9.50622559e-03_f32,
    7.72094727e-03_f32, 7.16018677e-03_f32, 6.04629517e-03_f32, 5.97000122e-03_f32,
];

pub static B2_DW1_B: [f32; 12] = [
    -7.69653320e-02_f32, 1.04141235e-02_f32, -3.37524414e-02_f32, 6.22070312e-01_f32, -5.00976562e-01_f32, 9.22851562e-02_f32, -7.64160156e-02_f32, -4.16503906e-01_f32,
    -3.29284668e-02_f32, -4.11376953e-01_f32, 6.04492188e-01_f32, 5.70983887e-02_f32,
];

pub static B2_PW1_W_Q: [i8; 144] = [
      -4,   34,  -77, -112,  -60, -124,  -61,   11,  127,   27,   50, -105, -127,   55,   -5,   22,
     -21,  -58,    7,   72,   -1,   35,   14,   30,  -18,  -92,   38,   42,  -21,    8,  -55, -127,
      89,   17,  -22,  -34,  -66,  -39,  -83,   27,  -67,  -27,  -12,  127,  -21,   12,   41,    4,
       1,  -54,   72,  -33,  127,   32,   52,   60,    2,  -35,  -50,  100,   90,  -81, -117,   97,
      15,  -54,  -53,  127,   63,  -89,  -15,   21,  118,  -17, -118,   65,   17,    6, -107,   25,
     127,   41, -104,   77,  -96,   78,  -29,  -44,  -36,   -4,   13,  -42,   27,  127,  -11,   23,
      32,   87,   18,  121,   44,  -82,  -77, -127,   50,  -81,   34,   93,  -53,   -1,   -4,  -81,
      64,  -53,   -3, -125,   97, -110, -127,  -59, -105,  -11,   16,   74,    9,   52,    1,  -67,
     -14,   35,    9, -127,  -51,   95,   14,  -17,  -19,    1,  -10,   83,   87,   83,   61,  127,
];

pub static B2_PW1_S: [f32; 12] = [
    3.96728516e-03_f32, 7.19070435e-03_f32, 5.44738770e-03_f32, 7.96508789e-03_f32, 2.39181519e-03_f32, 3.39508057e-03_f32, 2.38037109e-03_f32, 5.97763062e-03_f32,
    5.35583496e-03_f32, 3.75556946e-03_f32, 8.41522217e-03_f32, 4.85229492e-03_f32,
];

pub static B2_PW1_B: [f32; 12] = [
    -1.15722656e-01_f32, -2.32055664e-01_f32, 2.54882812e-01_f32, 8.06884766e-02_f32, -2.22656250e-01_f32, 3.15673828e-01_f32, 1.27944946e-02_f32, 3.02001953e-01_f32,
    -4.98352051e-02_f32, -2.15209961e-01_f32, 5.03417969e-01_f32, -1.37451172e-01_f32,
];

pub static B2_DW2_W_Q: [i8; 36] = [
      13,  127,  -73,   30, -127, -102,  -75,  -38, -127,  -45,  -71, -127,  -92,  127,   33,  -93,
    -127, -101,   -5,   -8, -127,  -28,  -85, -127,  -88, -112,  127,  -38,  -69, -127,  127,   20,
     -64,  127,   68,   97,
];

pub static B2_DW2_S: [f32; 12] = [
    4.26864624e-03_f32, 5.07736206e-03_f32, 6.45446777e-03_f32, 7.75909424e-03_f32, 4.19998169e-03_f32, 5.54275513e-03_f32, 2.48336792e-03_f32, 5.77163696e-03_f32,
    3.67546082e-03_f32, 8.95690918e-03_f32, 5.24902344e-03_f32, 1.02081299e-02_f32,
];

pub static B2_DW2_B: [f32; 12] = [
    2.14477539e-01_f32, -2.62451172e-01_f32, 3.96484375e-01_f32, -4.08935547e-01_f32, -3.16894531e-01_f32, -9.49096680e-02_f32, -4.43847656e-01_f32, 6.86035156e-01_f32,
    -6.79931641e-02_f32, 3.06884766e-01_f32, -4.54833984e-01_f32, 1.46362305e-01_f32,
];

pub static B2_PW2_W_Q: [i8; 144] = [
      27,  -74,   64,   -9,   36,  -54,  -46,  127,  -17,   -8,    2,   29,  -19,  -22,   -1,   29,
      76,  127,   22,   21,  -90,  -13,  -14,   -7,   17,   -5,  -27,   17,  -74,   -7,  -67,   52,
    -127,   54,  -20,   16,   75, -117, -112, -127,  -45,    8,    1,  -34,  124,  118,   74,   42,
    -127,   21,   30,   50,   62,  -70,   83,  121,   12,  -64,   -1,   14,  127,  -11,   92,   62,
      23,   76,   -2,   70,   15,   45,  -62,  -66,   -5,   -6, -105,   -5,   26,  -44,   15,  -27,
      95,   51,  127,   51,  -14,  -49,  -36,  -74,   -2,  -38,   60,   40, -127,  -21,  -68,  -19,
     101,    1,  -24,  -35,   17,   16,  -62,   71,    8, -127,  -64,   23,   36,   -2,   92,  -19,
       9, -127,    4,  -40, -122,   15,  -42,   14,  125, -127,   83,  -17,    9,   48,  123,  -97,
     -45,  -33,   45,  -83,  -12,    5,   67,  -33,  -42,  -68,  -18,  -14,  -73,  -20,  -35, -127,
];

pub static B2_PW2_S: [f32; 12] = [
    4.65774536e-03_f32, 5.34439087e-03_f32, 5.76400757e-03_f32, 2.96401978e-03_f32, 3.43894958e-03_f32, 2.07519531e-03_f32, 5.49697876e-03_f32, 4.10461426e-03_f32,
    4.22668457e-03_f32, 6.43157959e-03_f32, 3.51905823e-03_f32, 5.02395630e-03_f32,
];

pub static B2_PW2_B: [f32; 12] = [
    -1.53198242e-01_f32, -1.45629883e-01_f32, 2.53906250e-02_f32, -8.22143555e-02_f32, 2.01660156e-01_f32, 1.27929688e-01_f32, 1.44165039e-01_f32, -3.04931641e-01_f32,
    -2.13134766e-01_f32, -2.11181641e-01_f32, 9.41162109e-02_f32, 2.25830078e-02_f32,
];

pub static SE2_1_W_Q: [i8; 48] = [
       3,   65,  -51,   61,  -45,   -2, -123,  -37,  -74,  -48,  -90, -127,   63,  127,    4,   46,
     -14,  -35,  -33,   39,  -35,   10,   48,  -24, -127,   78,  -14,   25,  -81,    1,  -86,   54,
    -117,   -6,    1,  -36,    9,  -41,   36,  -84,   42,   83,  -23,   82,  -96,  104,   23,  127,
];

pub static SE2_1_S: [f32; 4] = [
    2.04277039e-03_f32, 6.71768188e-03_f32, 2.54440308e-03_f32, 4.35256958e-03_f32,
];

pub static SE2_1_B: [f32; 4] = [
    -1.47460938e-01_f32, -2.76123047e-01_f32, -1.21582031e-01_f32, -1.14868164e-01_f32,
];

pub static SE2_2_W_Q: [i8; 48] = [
      52,  -61,   48,  127,   20,   37,  -42,  127,   -9, -127,   49,  -20,   -4,   79,  -25, -127,
      18,   44,   21,  127,    2,  -70,  -34, -127,   83,   -8, -127,  127,   37,  -24,  -35,  127,
      68,   45,  -58,  127,   10,  -34,   94,  127,  -75,  127,  -36,  -75, -127,  116,   36,  124,
];

pub static SE2_2_S: [f32; 12] = [
    7.83538818e-03_f32, 1.23519897e-02_f32, 9.05609131e-03_f32, 8.54492188e-03_f32, 4.59289551e-03_f32, 6.87789917e-03_f32, 3.18336487e-03_f32, 4.05120850e-03_f32,
    7.09152222e-03_f32, 3.94821167e-03_f32, 5.16891479e-03_f32, 2.74848938e-03_f32,
];

pub static SE2_2_B: [f32; 12] = [
    -6.73217773e-02_f32, -6.55273438e-01_f32, 5.76660156e-01_f32, 3.08593750e-01_f32, 7.26562500e-01_f32, 4.68994141e-01_f32, 6.25488281e-01_f32, 2.79052734e-01_f32,
    -2.45971680e-01_f32, -9.30023193e-03_f32, -1.79687500e-01_f32, -2.71240234e-01_f32,
];

pub static HEAD_W_Q: [i8; 288] = [
      50,   51,  -59,   -7,   88,   27,  -41,    4,  -11,  -13,  -13,  -46,   24,  -74, -127,   18,
      69,   48,  -31,   59,   14,  -22,   72,   16,  -25,   77,   33,  -50,  -15,   31,  -49,   11,
      65,   -5,   15,   10,    2,   36,   21,  -69,  115, -127,  -15,   86,   48,  -46,   14,    6,
      11,   28, -126,    7,   21,   75,  -19,   16,   -1,  -44,  -17,    4,  100, -104, -127,   15,
     103,  -19,  -21,   27,   51,   -2,   60,   41,   16,   71,  -77,  -27,   94,   12,  -46,   17,
      20,  -27,   17,  -15,  111,  -73, -127,   65,   31,   55,  -85,   95,  -28,   -3,   67,  -19,
     -42,   61,   54,  -58,   -5,   42,  -61,   26,   35,    8,   10,   52,   17,   40,   63,  -54,
     117, -127,  -56,   97,   52,  -42,  -15,   23,   14,   30,  -63,    5,   12,   33,  -27,   20,
       2,    4,  -33,  -31,   65, -104, -127,   10,   48,  -15,   14,   67,   64,   16,   52,   61,
       3,   75,  -51,  -32,   62,   21,  -61,   60,    1,  -30,   75,  -53,   89,  -45, -127,   35,
      35,   30,  -79,  126,  -17,   31,   79,   -3,  -64,   22,  127,  -49,  -13,   41,  -66,   37,
      17,   46,  -57,   72,   35,   40,   57,  -77,  117,  -72,  -70,  100,   59,  -35,   11,   67,
     -29,   24,  -24,  -15,   -7,  -18,   13,    4,   60,   26,  -20,   -2,   91,  -93, -106,   49,
       2,    5,   40,  127,    8,   76,   15,   10,   -7,   64,  -17,  -58,   44,   30,  -13,   53,
     -34,  -54,  112,  -31,   69,  -12, -127,   16,   52,   80, -102,  125,    2,   71,   67,  -44,
     -93,  -12,  127,  -61,  -17,   27,  -16,   50,   31,   70,  -98,   58,  116,   48,   58,  -49,
     100,  -34,  -82,   15,   28,  -14,    7,  115,  -56,   20,   13,  -16,    0,  -18,   45,   67,
      66,   34,   30,   -9,   95,  -77,  -79,   70,  -53,  -12,   50,  127,   13,   66,  -15,   13,
];

pub static HEAD_S: [f32; 12] = [
    4.84085083e-03_f32, 3.88526917e-03_f32, 4.34112549e-03_f32, 3.47137451e-03_f32, 3.94439697e-03_f32, 4.26483154e-03_f32, 3.14903259e-03_f32, 3.34548950e-03_f32,
    3.51142883e-03_f32, 3.14331055e-03_f32, 3.20243835e-03_f32, 2.91633606e-03_f32,
];

pub static HEAD_B: [f32; 12] = [
    -2.19116211e-02_f32, 4.75769043e-02_f32, 2.81906128e-03_f32, -2.50488281e-01_f32, -1.09802246e-01_f32, 2.73132324e-02_f32, -1.30981445e-01_f32, -1.42089844e-01_f32,
    -1.07238770e-01_f32, -1.78985596e-02_f32, -2.41088867e-01_f32, -1.34521484e-01_f32,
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
    5.14814785e+00_f32, 7.13053225e+00_f32, 1.10863892e+01_f32, 1.63371392e+01_f32,
];

pub static CQR_HI: [f32; 4] = [
    -1.23088570e+00_f32, -6.86128064e-01_f32, -3.34762717e+00_f32, -3.98641624e+00_f32,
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
