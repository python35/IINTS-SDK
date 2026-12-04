//! Auto-generated `#![no_std]` zero-dependency INT8 MCU module (`iints.forecasting.deployment.mcu_export`).
//! Model ID           : `iints-micro-c12-pkpd-fault-kd-v1-int8`
//! Target MCUs        : `thumbv7em-none-eabihf` (nRF52840 / STM32L4), `thumbv8m.main-none-eabihf` (STM32U5), `xtensa-esp32s3-none-elf`
//! Parameters         : `1484`
//! Compact INT8 ROM   : `1964` bytes (`1.918 KiB`)
//! Heap Allocations   : `0` (strictly `#![no_std]`, zero `alloc`, zero external crates)
//! Safety Gate        : `CLINICAL_USE = false`, `MEDICAL_DEVICE = false` (pre-clinical research only)

#![allow(clippy::excessive_precision, clippy::needless_range_loop)]

pub const CLINICAL_USE: bool = false;
pub const MEDICAL_DEVICE: bool = false;
pub const MODEL_ID: &str = "iints-micro-c12-pkpd-fault-kd-v1-int8";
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
      -2,   51,  -18,  127,   40,   -5,   -3,    2,    4,    3,   -4,    3,   17,  -97,  116,   76,
     111, -127,  -80,  107,  -10,  -11,    6,   41, -104,   -8, -127,   21,   -5, -103,  108,  -16,
      17,  -78,  -34,    7,   14,  127,   48,   84,  114,    8,  -72,   18,    6, -127,  -19,    9,
      64,   25,  -93,    1,   70,    5,    8,   -3,  -52,  -34,   22,  -82,  127,  -98,   48,  -47,
      34,  -42,  -24,    8,  -30,   -3,   78,  -63,   62,   39,  -67,  -11, -127,   24,  127,   44,
     -18,   34,  -20,   57,   73,  -89,  -21,  -50, -104,   77,   28,  -32,  127,   69,  -37,  104,
      48,  -65,  -12,  -50,  -14,   -5,    3,    5,  -27,   46,  -26,   16, -127,  -38,   85,  -18,
     -25,   -3,   48,  127,    8, -120,  111,  -80,  -88,   -4,   10,   -2,   -1,   35, -127, -113,
      39,   16,   26,   32,
];

pub static STEM_S: [f32; 12] = [
    8.56781006e-03_f32, 2.76565552e-03_f32, 4.81033325e-03_f32, 2.77519226e-03_f32, 6.11495972e-03_f32, 4.52041626e-03_f32, 5.68771362e-03_f32, 3.31687927e-03_f32,
    3.89289856e-03_f32, 6.76345825e-03_f32, 2.88009644e-03_f32, 6.63375854e-03_f32,
];

pub static STEM_B: [f32; 12] = [
    5.54687500e-01_f32, 6.45996094e-01_f32, 6.07910156e-02_f32, -1.20849609e-01_f32, 1.11267090e-01_f32, 1.58081055e-01_f32, 3.24707031e-01_f32, 5.53222656e-01_f32,
    6.54785156e-01_f32, 3.17626953e-01_f32, 4.98291016e-01_f32, -3.80249023e-02_f32,
];

pub static B1_DW1_W_Q: [i8; 36] = [
      54,   34,  127,  127,   83,  -46,  -44,  -80, -127,    2,  127,  -56,  127,   69,   85,  -17,
     104,  127,  -65, -127,   20,   -1,  -41,  127,   12, -127, -116,  -57,   79, -127, -127,  -65,
     -83,   81,   83, -127,
];

pub static B1_DW1_S: [f32; 12] = [
    7.11822510e-03_f32, 7.72857666e-03_f32, 5.58853149e-03_f32, 5.41687012e-03_f32, 5.34820557e-03_f32, 5.68771362e-03_f32, 4.94003296e-03_f32, 7.07244873e-03_f32,
    4.53948975e-03_f32, 3.26156616e-03_f32, 3.26919556e-03_f32, 5.35202026e-03_f32,
];

pub static B1_DW1_B: [f32; 12] = [
    -9.13696289e-02_f32, 4.13574219e-01_f32, 1.78955078e-01_f32, -4.85839844e-01_f32, 1.97509766e-01_f32, 1.42944336e-01_f32, 2.81250000e-01_f32, -3.23242188e-01_f32,
    -7.73620605e-03_f32, -1.20925903e-02_f32, -2.08984375e-01_f32, -1.90917969e-01_f32,
];

pub static B1_PW1_W_Q: [i8; 144] = [
      36,   22,   21,  -38,   35,   -6, -127,   60,  -19,    1,    4,  -14,    6,  -44, -127,  -55,
     -21,   76, -102,   83,  -85,  -47,   -2,  113,  127,  -59,  -50,  -58,   -7,   23,   12,  -20,
      13, -109,   19,   36,    1, -127,  -45,   28,   93,   40,    8,  -76,   55, -100,  -40,  -82,
    -127,   80, -113,  -49,   70,   21, -118,  -40,  -48,    9,  -10,  -45,    0, -101,  120,  -60,
      66,  -37,   29, -127,   36,  -72,   15,  -98,  -70,  105,  124,  -40,  -48,  -51,  -21, -127,
       5,   -7,  -12,  -18, -118,   71,  103,  -81,    5,  -28,   57, -127,  -27,    7,  -64,    0,
      -5,   23,  -34,   82,  -15,    8, -127,  -60, -114,  -66, -121,  -18,   -8,   46,   17,  -42,
     -11,  -36,   25,  127,  -40,    4,   53,   51,  -10, -127,  -28,   10,   66,   53,   26,   41,
      15,  -47,  -20,  -25, -105, -102,  -23,  -46, -127,  -70,   34,  -11,  -38,  -64,   94,  -55,
];

pub static B1_PW1_S: [f32; 12] = [
    8.16345215e-03_f32, 4.90188599e-03_f32, 5.88226318e-03_f32, 7.15255737e-03_f32, 3.82995605e-03_f32, 5.08117676e-03_f32, 4.82177734e-03_f32, 4.72259521e-03_f32,
    3.59535217e-03_f32, 6.02722168e-03_f32, 9.68170166e-03_f32, 2.68936157e-03_f32,
];

pub static B1_PW1_B: [f32; 12] = [
    -6.72607422e-02_f32, 1.82250977e-01_f32, 4.42199707e-02_f32, -8.78295898e-02_f32, 3.16650391e-01_f32, -2.53143311e-02_f32, 2.10449219e-01_f32, -4.05883789e-02_f32,
    -4.22363281e-01_f32, -4.02587891e-01_f32, 2.13745117e-01_f32, -2.48779297e-01_f32,
];

pub static B1_DW2_W_Q: [i8; 36] = [
     -17,  127,   93,  122,  114,  127,  -22,   83,  127,   -3, -127,   80,  -17,  -97, -127,   92,
     127,  100,  -66, -127,  -95,   43,   64,  127, -127,  -71, -108,  127,  126,  116,   56, -127,
      33, -127,   38,   88,
];

pub static B1_DW2_S: [f32; 12] = [
    3.61442566e-03_f32, 4.60815430e-03_f32, 8.09478760e-03_f32, 7.38143921e-03_f32, 8.04138184e-03_f32, 6.01577759e-03_f32, 6.98089600e-03_f32, 6.40106201e-03_f32,
    8.32366943e-03_f32, 7.54165649e-03_f32, 9.70458984e-03_f32, 3.94058228e-03_f32,
];

pub static B1_DW2_B: [f32; 12] = [
    3.56140137e-02_f32, 4.42626953e-01_f32, -5.59570312e-01_f32, -1.68579102e-01_f32, 4.90966797e-01_f32, -1.98364258e-02_f32, -1.60644531e-01_f32, -2.76367188e-01_f32,
    2.38891602e-01_f32, 2.13623047e-01_f32, 2.03125000e-01_f32, 4.18701172e-02_f32,
];

pub static B1_PW2_W_Q: [i8; 144] = [
      22,   27,  105, -100,   32,   -8,   43,  127,    0,  -29, -119,  -19,    0,   16,  -10,  -97,
      42,   22,   41,  127,  -52,  104,  -98,  -19,   40,    1,  -33, -124,   53,   25,  -18,  -13,
      15,   41, -127,  -16,  -72,   32,  -13,   48, -127,   64,  -36,   81,   43,   99,  -56,   37,
      40,   -9,   16,  127,   56,   25,  -53,   40,   18,   47,  -42,   15,    6,   77,   -9,   14,
     -34,  127,   62,  -32,   64,  -24,  -17,  -14,   65,   88,  127,   96,   35, -125,  -92,  -11,
      33,   63,  -38,  -12,   62,  -14,  -41,   -6,   -8,    8,  104,   20,   50,  127,   18,   15,
      34,   38,  -60,  -82,   38,  127,   62,  -73,  -18,  -45,  -34,   61,   67,   44,  -27,   -7,
      24,   26,   12,   64,  127,    1,   28,  -68,  127,  -69,  -30,   17,  -28,   62,   -8,   82,
      98,   49,   24,  -11,   39,    8,  -31,  -73,   64,  127,   61,   54,  -16,   -5,   19,   34,
];

pub static B1_PW2_S: [f32; 12] = [
    8.34655762e-03_f32, 4.91333008e-03_f32, 8.63647461e-03_f32, 4.47082520e-03_f32, 5.33294678e-03_f32, 5.45501709e-03_f32, 3.64303589e-03_f32, 5.93185425e-03_f32,
    3.73268127e-03_f32, 4.41360474e-03_f32, 3.62014771e-03_f32, 5.17272949e-03_f32,
];

pub static B1_PW2_B: [f32; 12] = [
    -2.08862305e-01_f32, -9.69238281e-02_f32, 4.73632812e-02_f32, 5.13610840e-02_f32, 2.64892578e-01_f32, -3.91540527e-02_f32, 2.61718750e-01_f32, 2.32666016e-01_f32,
    2.63427734e-01_f32, -8.69140625e-02_f32, 3.37219238e-02_f32, 2.37792969e-01_f32,
];

pub static SE1_1_W_Q: [i8; 48] = [
    -126,  -43, -127,  -70,  -73,   44,  -14,  -64,  -28,  -83,   -2,    2,  -38,  -10,   30,    5,
     -24,  -55,   12,  104,   56,  -12,  127,    3,  127,   34,    8,   28,   55,    1,   25,   62,
      -8,    9,   47,  -13,  -15,   13,   -8, -127,   62,  -61,  -70,   32,  -70,  -62,  -45,  -51,
];

pub static SE1_1_S: [f32; 4] = [
    2.63214111e-03_f32, 6.03866577e-03_f32, 6.85882568e-03_f32, 2.13623047e-03_f32,
];

pub static SE1_1_B: [f32; 4] = [
    -2.46826172e-01_f32, 2.21099854e-02_f32, 1.96044922e-01_f32, -2.33276367e-01_f32,
];

pub static SE1_2_W_Q: [i8; 48] = [
     -94,  125, -127,   83,  -59,  -47,  127,   50,  -86,  127, -120,  -56,   47,  127,   34,  -51,
      27, -117,  127,  -49,  -22, -127,   -6,  108,   40, -127,   -6,  -11, -127,  -63,  -26,   33,
     -82,   85,  -46,  127,   33,  127,   95,  -37,  -37,    4,  127,    0,  -20,  127,  -24,  -66,
];

pub static SE1_2_S: [f32; 12] = [
    3.32450867e-03_f32, 5.55419922e-03_f32, 5.61523438e-03_f32, 5.80596924e-03_f32, 4.45938110e-03_f32, 4.40216064e-03_f32, 5.13076782e-03_f32, 3.21960449e-03_f32,
    1.45435333e-03_f32, 2.00271606e-03_f32, 8.54492188e-03_f32, 6.37435913e-03_f32,
];

pub static SE1_2_B: [f32; 12] = [
    -1.12854004e-01_f32, 1.05664062e+00_f32, 8.44726562e-01_f32, 8.06640625e-01_f32, -1.08459473e-01_f32, 5.00488281e-01_f32, -1.52343750e-01_f32, 4.53369141e-01_f32,
    6.82617188e-01_f32, 5.67871094e-01_f32, 5.58593750e-01_f32, 5.63964844e-01_f32,
];

pub static B2_DW1_W_Q: [i8; 36] = [
     -84,  -21, -127, -127, -100,   31,  -31,   75,  127,   61,   12, -127, -101,  -90, -127,    8,
    -127,  -86,  -74,  -77, -127,   37,  127,   52,  -27,   31, -127,  -54,   44, -127,   20,  127,
     113,   35, -127,    1,
];

pub static B2_DW1_S: [f32; 12] = [
    6.02722168e-03_f32, 4.53948975e-03_f32, 7.96508789e-03_f32, 8.49914551e-03_f32, 5.92803955e-03_f32, 9.75036621e-03_f32, 5.54656982e-03_f32, 8.85009766e-03_f32,
    7.76290894e-03_f32, 5.87463379e-03_f32, 5.48171997e-03_f32, 6.66809082e-03_f32,
];

pub static B2_DW1_B: [f32; 12] = [
    1.38427734e-01_f32, 1.76269531e-01_f32, 2.91015625e-01_f32, 2.86132812e-01_f32, -3.88183594e-01_f32, 2.05688477e-01_f32, -1.02844238e-01_f32, -4.74609375e-01_f32,
    -4.75158691e-02_f32, -3.21044922e-01_f32, 4.83154297e-01_f32, 1.82739258e-01_f32,
];

pub static B2_PW1_W_Q: [i8; 144] = [
     113,  -19,  -27, -127,  -48,  -31,  -36,  -57,   45,   52,   59,  -93,  -86,   37,   10,  -57,
       1,  110,   -3,  127,  -28,    6,  -32,    5,   65, -118,  -50,   71, -101,   86,  -55,  -27,
     125,   24,  -10,  127,  -38,  -58,  -85,  127,  -76, -115,   -3,   55,  -20,    8,   30,  -57,
      34,    9,   35, -127,    6,   55,   37,   83,   -9,  -19,   -9,   52, -127,  -15,  -41,   41,
      29,  -93,    4,  -32,  -53,  -75,    4,  -82,    2,   -8, -115,  -41,  -85, -127,  -53,  -10,
      79,  -38,  -99,   79,   -2,  127,  -16,   13,  -21,   15,  -20,   28,  -12,   14,   14,   56,
      67,   -2,  -34,   36,   34,  -13,  -30, -127,   66,  -19,   28,  -80,  -43,   38,   -7,  -34,
      39, -127,    1, -100,   16, -112,  -89,  -75,  -27,   23,  -14,   13,  -47,   32,   47,  -79,
     -19,  -17,   38, -127,   38,  -39,   61,  -29,    2,   44,   65,  127,   20,   99,   70,   35,
];

pub static B2_PW1_S: [f32; 12] = [
    6.78253174e-03_f32, 6.13784790e-03_f32, 3.81660461e-03_f32, 7.05337524e-03_f32, 6.16836548e-03_f32, 5.02014160e-03_f32, 4.51660156e-03_f32, 1.29165649e-02_f32,
    7.45010376e-03_f32, 5.19561768e-03_f32, 7.77816772e-03_f32, 4.99343872e-03_f32,
];

pub static B2_PW1_B: [f32; 12] = [
    5.08880615e-03_f32, -8.44726562e-02_f32, 2.21191406e-01_f32, -3.36181641e-01_f32, -5.95092773e-02_f32, 2.05688477e-01_f32, -1.93725586e-01_f32, 2.32421875e-01_f32,
    1.39617920e-02_f32, -1.31713867e-01_f32, 3.41308594e-01_f32, -8.00170898e-02_f32,
];

pub static B2_DW2_W_Q: [i8; 36] = [
      68,  104, -127,  -54,  -84, -127,  -52,  -64, -127,  -32,  -37, -127,  -23,   70,  127,   64,
    -127,  -72,   -8,  -18, -127,   75,   61,  127,   59,   38,  127,  127,   81,    1,  127,   67,
     -46,  127,    9,   99,
];

pub static B2_DW2_S: [f32; 12] = [
    5.20324707e-03_f32, 5.88226318e-03_f32, 6.97326660e-03_f32, 9.65118408e-03_f32, 8.10241699e-03_f32, 4.51278687e-03_f32, 1.08108521e-02_f32, 3.94439697e-03_f32,
    5.81359863e-03_f32, 8.68988037e-03_f32, 3.88717651e-03_f32, 8.55255127e-03_f32,
];

pub static B2_DW2_B: [f32; 12] = [
    2.51953125e-01_f32, -4.70458984e-01_f32, 4.07958984e-01_f32, -2.93701172e-01_f32, -2.68066406e-01_f32, -7.70263672e-02_f32, -3.51074219e-01_f32, 6.44531250e-01_f32,
    -5.25512695e-02_f32, 1.33544922e-01_f32, -4.39453125e-01_f32, 1.31591797e-01_f32,
];

pub static B2_PW2_W_Q: [i8; 144] = [
     -30,  -13,  -25,  -31,  -59,  -83,  -33,  102, -127,   75,  -36,  -38,   28,   19,  -76,   -3,
      23,    5,   -9,  -19,  -19,   14,  127,   -5,   17,  -58,  127,   14,  -16,  -27,   14,   31,
      72,   15,  -14,  -11,  127,  -83, -125,  -74,   95,  -34,   72,   37,   33,   84,   84,   20,
      20,   32, -127,   37,  -59,   58,  -29,   31,  115,  -17,   49,   -4,  -18,   45,   25,   -5,
       2, -127,  -90,   98,  -44,   36,  -46,  -49,   75,  -36,   23,  -31,   55,   22,   26,   34,
     127,   44,    5,   43,  -92, -112,   61, -127,   29,  -20,   48,   75,   28,   25,   86,   34,
     -52,    9,  127,    6,  -36,  -14,  -96,   -8,  -44,   -9,   74,   51,  107,   77,   94,  -59,
      69,   19,  -36,  -36,  127,  101,   17,  -81,  127,  -68,  -80,  -17,   50,   28,   78,   -5,
     -48,  -38,   57,   69,  -36,   34,   60,  -66,  -32,  -67,  -85,   10, -127,   63,  -94,  -64,
];

pub static B2_PW2_S: [f32; 12] = [
    4.18090820e-03_f32, 7.40814209e-03_f32, 6.09588623e-03_f32, 3.65257263e-03_f32, 9.64355469e-03_f32, 3.74794006e-03_f32, 6.82449341e-03_f32, 2.65121460e-03_f32,
    4.40597534e-03_f32, 3.32832336e-03_f32, 4.30297852e-03_f32, 3.90052795e-03_f32,
];

pub static B2_PW2_B: [f32; 12] = [
    -2.07275391e-01_f32, 2.95166016e-01_f32, 9.91821289e-02_f32, -2.35137939e-02_f32, 4.36523438e-01_f32, 2.41577148e-01_f32, 2.50732422e-01_f32, -2.64648438e-01_f32,
    -2.37060547e-01_f32, -1.88476562e-01_f32, 2.90771484e-01_f32, 8.64257812e-02_f32,
];

pub static SE2_1_W_Q: [i8; 48] = [
       3,   65,  -51,   61,  -45,   -2, -123,  -37,  -74,  -48,  -90, -127,  127,   96,   29,   15,
      19,  -97,   42,   78,  -80,  -27,   54,  -68,  -64,  127,  -13,   51,  -50,   37,  -46,  -11,
      12,   12,  -17,   18,  -52, -127,  -11,   -1,  -72,   64,   21,   95, -106,   71,   90,   52,
];

pub static SE2_1_S: [f32; 4] = [
    2.04277039e-03_f32, 4.20379639e-03_f32, 6.22558594e-03_f32, 5.55419922e-03_f32,
];

pub static SE2_1_B: [f32; 4] = [
    -1.47460938e-01_f32, -2.56835938e-01_f32, -2.28881836e-01_f32, -5.38330078e-02_f32,
];

pub static SE2_2_W_Q: [i8; 48] = [
      35,  -79,   68,  127,   43, -101, -127,  109,  -15,  -74,   50, -127,   -7,  118, -127,   18,
       8,  -41,  -50, -127,    2,  -63,   40,  127,   34,   37, -127,  101,   29,   -3,   56,  127,
      54,   68, -127,   22,   10,  -30,   85,  127,  -45,   95, -127,   35,  -74,  -29,  127,    3,
];

pub static SE2_2_S: [f32; 12] = [
    1.16729736e-02_f32, 5.87081909e-03_f32, 5.55419922e-03_f32, 5.16891479e-03_f32, 1.03302002e-02_f32, 6.66809082e-03_f32, 7.77435303e-03_f32, 5.27572632e-03_f32,
    8.91876221e-03_f32, 4.07028198e-03_f32, 8.71276855e-03_f32, 4.71496582e-03_f32,
];

pub static SE2_2_B: [f32; 12] = [
    1.38320923e-02_f32, 1.53564453e-01_f32, 8.06152344e-01_f32, 4.30175781e-01_f32, 4.86816406e-01_f32, 1.68823242e-01_f32, 4.16503906e-01_f32, -4.85839844e-02_f32,
    1.09497070e-01_f32, -2.56347656e-02_f32, -3.27148438e-01_f32, -1.63818359e-01_f32,
];

pub static HEAD_W_Q: [i8; 288] = [
      45,   41,   12,  -17,   96,  -10,  -26,   43,   40,   33,    1,  -59,  -15,  -20, -127,   31,
    -112,    2,  -14,   56,   20,   24,   72,   43,   24,   29,  127,  -76,    8,   81,  -70,  -34,
      53,   23,    7,   -1,   89,   24,  103,  -46,   37,  -33,  -29,   64,   38,   17,  -39,   63,
      28,   21,  -16,    0,   71,   14,    4,   21,    9,   32,   34,  -22,  102,  -53, -127,   91,
     -87,  -26,    9,   35,   47,   84,  -11,   59,    3,   40,    0,  -35,   92,   -9,  -23,   13,
      52,   47,   49,  -29,   66,  -28,  -87,   58, -127,  -30,  -36,  102,   69,    5,   51,  -14,
      18,   11,   75,  -87,   10,   74,  -56,  -23,   73,   32,  -18,   57,  127,   -6,  107,  -37,
      46,    0,  -58,   52,   73,   18,  -48,   57,   15,   33,  -29,   26,   66,   12,    8,   34,
       9,   56,    3,  -33,   75,  -84, -127,   69, -113,    9,   53,   21,   54,  115,    7,   72,
     -22,   50,    4,  -35,   91,    2,  -54,  -24,   75,   86,   66,  -22,  105,  -47,  -96,   11,
    -125,  -37,    6,  127,  126,  -31,   60,  -12,   50,  -11,   71,  -44,   -5,   59,  -27,  -27,
      71,   91, -102,  108,   98,  -74,   47,  -57,   44,   86,  -50,   12,   63,   -2,  -30,  127,
     -30,   32,  -66,   29,   40,   30,   64,  -15,   25,   83,   49,   -9,   64, -103,  -37,   89,
    -127,   45,   98,   55,   -9,   72,  -42,   14,  -26,   30,   15,  -34,   79,  -16,  -19,  -23,
      70,   79,   54,   23,  108,  -40,  -94,  -16, -127,    8,   -8,   95,  116,  -49,   90,  -35,
      28,  -24,   54,  -28,   -7,   56,   21,   -5,   52,  116, -124,  116,   83,  -83,   51,  -22,
      13,  112,  -35,  -51,  -21,  -22,  -56,  127,  -42,   35,  -55,   50,   20,   46,   75,  -29,
      33,   86,   68,  -29,   44,  -97,  -10,   43,  -91,   11,  127,   74,  -17,   18,  -33,   28,
];

pub static HEAD_S: [f32; 12] = [
    4.84848022e-03_f32, 5.51223755e-03_f32, 4.29916382e-03_f32, 4.03594971e-03_f32, 3.97109985e-03_f32, 3.61824036e-03_f32, 3.52287292e-03_f32, 2.95829773e-03_f32,
    2.89344788e-03_f32, 3.51905823e-03_f32, 2.86293030e-03_f32, 2.81524658e-03_f32,
];

pub static HEAD_B: [f32; 12] = [
    -2.49938965e-02_f32, -9.55810547e-02_f32, -2.19482422e-01_f32, -8.89282227e-02_f32, -9.42382812e-02_f32, -9.80224609e-02_f32, -6.71997070e-02_f32, -9.32617188e-02_f32,
    -1.20697021e-02_f32, 9.11712646e-03_f32, -7.59887695e-02_f32, 5.79223633e-02_f32,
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
    7.63764483e+00_f32, 8.91317120e+00_f32, 9.08153101e+00_f32, 1.15156342e+01_f32,
];

pub static CQR_HI: [f32; 4] = [
    -1.54151883e+00_f32, -1.78194852e+00_f32, -3.38202152e+00_f32, -4.49259353e+00_f32,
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
