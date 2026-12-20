`timescale 1ns/1ps
// neat_fb: the filter bank, block B of the plan. Once per bin, in the edge that ends the FILT cycle, for every
// projection p and every speed kidx (golden() in pipeline/gamam_hw.py: z, S, F):
//   z[p]       = acc[p] * 2^FZ - beta[p]                          the bin's sum, centred, with FZ fractional bits
//   S[kidx][p] = S - (S >>> K) + z[p]                             a leaky integrator: it forgets 1/2^K per bin
//   F[j]       = clamp(S[kidx][p] >>> SH, -2^(F_BITS-1), 2^(F_BITS-1) - 1),   j = P*kidx + p
// with K = 3, 4, 5, 6, 8 (memories of about 32 ms to 1 s) and SH, the register widths and the formats from
// neat_config.vh. ">>>" rounds down, like numpy's ">>". No saturation inside: the widths hold every value.
//
// Power:
//   - All 100 filters update in the same single edge per bin, behind one clock gate: each filter register gets
//     one clock edge per bin and none while events arrive.
//   - Operand isolation: outside the FILT cycle the filters see acc = 0 (so z = -beta, a constant). The event sums
//     change with every event, but the adders behind them change only around the one edge per bin that needs them.
//     (Idea seen in smallwave's hyb_fb.v and in J.d'Arc's GamAM-MLP, both Apache-2.0.)
//   - One module per projection (neat_fch, kept as a unit by the synthesis): its z and its 5 filters stay together.
// The features F are wires from the filter registers: they change once per bin.

// one leaky integrator and its feature
module neat_flt #(
  parameter integer K      = 3,      // leak shift: S forgets 1/2^K per bin
  parameter integer SH     = 8,      // feature shift
  parameter integer WS     = 20,     // register width (holds every value)
  parameter integer W_Z    = 17,     // input width
  parameter integer F_BITS = 8       // feature, signed
)(
  input  wire                     clk,      // gated: one edge per bin, and in reset
  input  wire                     reset,
  input  wire signed [W_Z-1:0]    z,
  output wire        [F_BITS-1:0] f
);
  reg  signed [WS-1:0] s;
  wire signed [WS-1:0] zs = z;                            // sign-extended
  wire signed [WS-1:0] sn = s - (s >>> K) + zs;
  always @(posedge clk)
    if (reset) s <= {WS{1'b0}};
    else       s <= sn;
  // feature: S >>> SH, saturated to F_BITS: it fits when the bits from F_BITS-1 up are all equal (all sign)
  wire signed [WS-1:0]        t   = s >>> SH;
  wire        [WS-F_BITS:0]   top = t[WS-1:F_BITS-1];
  wire                        fits = (&top) | ~(|top);
  assign f = fits ? t[F_BITS-1:0] : {t[WS-1], {(F_BITS-1){~t[WS-1]}}};   // else -2^(F_BITS-1) or 2^(F_BITS-1)-1
endmodule

// one projection: its centred sum z and its 5 filters
(* keep_hierarchy *)
module neat_fch #(
  parameter integer W_ACC  = 9,
  parameter integer W_Z    = 17,
  parameter integer FZ     = 8,
  parameter integer F_BITS = 8,
  parameter integer K0 = 3, K1 = 4, K2 = 5, K3 = 6, K4 = 8,           // leak shifts
  parameter integer SH0 = 8, SH1 = 8, SH2 = 9, SH3 = 10, SH4 = 11,    // feature shifts
  parameter integer WS0 = 20, WS1 = 21, WS2 = 22, WS3 = 23, WS4 = 25  // register widths
)(
  input  wire                  clk,      // gated: one edge per bin, and in reset
  input  wire                  reset,
  input  wire                  en,       // the FILT cycle: the event sum is valid
  input  wire [W_ACC-1:0]      acc,
  input  wire [W_Z-1:0]        beta,
  output wire [5*F_BITS-1:0]   f         // the feature of speed kidx in bits [kidx*F_BITS +: F_BITS]
);
  localparam integer WM = (W_Z > W_ACC + FZ ? W_Z : W_ACC + FZ) + 1;   // wide enough for the exact difference
  wire signed [W_ACC-1:0] a  = en ? acc : {W_ACC{1'b0}};                // operand isolation (see above)
  wire signed [W_Z-1:0]   b  = beta;
  wire signed [WM-1:0]    zw = (a <<< FZ) - b;                         // a and b sign-extended to WM bits
  wire signed [W_Z-1:0]   z  = zw[W_Z-1:0];                            // |z| fits W_Z (neat_config.vh)
  neat_flt #(.K(K0), .SH(SH0), .WS(WS0), .W_Z(W_Z), .F_BITS(F_BITS)) u_f0 (.clk(clk), .reset(reset), .z(z), .f(f[0*F_BITS +: F_BITS]));
  neat_flt #(.K(K1), .SH(SH1), .WS(WS1), .W_Z(W_Z), .F_BITS(F_BITS)) u_f1 (.clk(clk), .reset(reset), .z(z), .f(f[1*F_BITS +: F_BITS]));
  neat_flt #(.K(K2), .SH(SH2), .WS(WS2), .W_Z(W_Z), .F_BITS(F_BITS)) u_f2 (.clk(clk), .reset(reset), .z(z), .f(f[2*F_BITS +: F_BITS]));
  neat_flt #(.K(K3), .SH(SH3), .WS(WS3), .W_Z(W_Z), .F_BITS(F_BITS)) u_f3 (.clk(clk), .reset(reset), .z(z), .f(f[3*F_BITS +: F_BITS]));
  neat_flt #(.K(K4), .SH(SH4), .WS(WS4), .W_Z(W_Z), .F_BITS(F_BITS)) u_f4 (.clk(clk), .reset(reset), .z(z), .f(f[4*F_BITS +: F_BITS]));
endmodule

// the bank: P projections x 5 speeds, one clock gate
module neat_fb #(
  parameter integer P      = 20,
  parameter integer W_ACC  = 9,
  parameter integer W_Z    = 17,
  parameter integer FZ     = 8,
  parameter integer F_BITS = 8,
  parameter integer K0 = 3, K1 = 4, K2 = 5, K3 = 6, K4 = 8,
  parameter integer SH0 = 8, SH1 = 8, SH2 = 9, SH3 = 10, SH4 = 11,
  parameter integer WS0 = 20, WS1 = 21, WS2 = 22, WS3 = 23, WS4 = 25
)(
  input  wire                    clk,
  input  wire                    reset,
  input  wire                    en,       // the FILT cycle: the filters update at the edge that ends it
  input  wire [P*W_ACC-1:0]      acc,      // acc[p] in bits [p*W_ACC +: W_ACC] (neat_ev)
  input  wire [P*W_Z-1:0]        beta,     // beta[p] in bits [p*W_Z +: W_Z] (neat_cfg)
  output wire [5*P*F_BITS-1:0]   f         // F[j], j = P*kidx + p, in bits [j*F_BITS +: F_BITS]
);
  wire gclk;
  neat_icg u_icg (.clk(clk), .en(reset | en), .gclk(gclk));
  genvar p, k;
  generate
    for (p = 0; p < P; p = p + 1) begin : g_ch
      wire [5*F_BITS-1:0] fp;
      neat_fch #(.W_ACC(W_ACC), .W_Z(W_Z), .FZ(FZ), .F_BITS(F_BITS),
                 .K0(K0), .K1(K1), .K2(K2), .K3(K3), .K4(K4),
                 .SH0(SH0), .SH1(SH1), .SH2(SH2), .SH3(SH3), .SH4(SH4),
                 .WS0(WS0), .WS1(WS1), .WS2(WS2), .WS3(WS3), .WS4(WS4)) u_fch (
        .clk(gclk), .reset(reset), .en(en), .acc(acc[p * W_ACC +: W_ACC]), .beta(beta[p * W_Z +: W_Z]), .f(fp));
      for (k = 0; k < 5; k = k + 1) begin : g_f
        assign f[(P * k + p) * F_BITS +: F_BITS] = fp[k * F_BITS +: F_BITS];
      end
    end
  endgenerate
endmodule
