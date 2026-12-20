`timescale 1ns/1ps
// neat_ro (LEAN): the read-out, block E of the plan (golden() in pipeline/gamam_hw.py: out = R H2):
//   out[a] = sum_m R[a][m] * H2[m]        a = x, y;  m = 0..H2N-1
// R (2 x H2N, signed R_BITS) belongs to the session and comes from the configuration store (neat_cfg, `ro`); H2 is
// the output of the trunk's layer 2 (unsigned H_BITS). The two accumulators are the circuit's outputs: they restart
// from 0 at the FILT edge of a bin, take the nonzero H2 one per cycle during `run` and then hold the result through
// out_valid until the next bin's FILT edge.
// LEAN: a sender (neat_send, DELTA = 0) goes through the nonzero H2 only (about 6.5 of 48 per bin), so the
// read-out lasts about 7 cycles instead of 48. The bus (m, H2[m]) holds between sends: the weight selects and the
// multipliers switch once per send. An accumulator's clock gate opens only when it adds (weight not 0).
// No saturation: W_OUT (neat_config.vh, from widths() of the model) holds every partial sum.
module neat_ro #(
  parameter integer H2N    = 48,      // inputs
  parameter integer H_BITS = 8,       // input, unsigned
  parameter integer R_BITS = 8,       // weight, signed
  parameter integer W_OUT  = 21,      // accumulator and output, signed
  parameter integer IW     = 7        // bits of an input index
)(
  input  wire                      clk,      // the ungated clock: the gates are inside
  input  wire                      reset,
  input  wire                      load,     // the FILT cycle: both accumulators restart from 0 at its last edge
  input  wire                      run,      // the read-out's phase
  input  wire [H2N*H_BITS-1:0]     h2,       // H2[m] in bits [m*H_BITS +: H_BITS] (neat_trunk)
  input  wire [2*H2N*R_BITS-1:0]   ro,       // R[a][m] in bits [(a*H2N + m)*R_BITS +: R_BITS] (neat_cfg)
  output wire                      done,     // nothing left: the phase ends at this edge
  output wire signed [W_OUT-1:0]   out_x,
  output wire signed [W_OUT-1:0]   out_y
);
  localparam integer W_P = R_BITS + H_BITS + 1;          // product: signed R_BITS x signed (H_BITS + 1)

  wire [IW-1:0]         m;
  wire signed [H_BITS:0] hs;                             // H2[m] >= 0, one zero bit on top: a signed operand
  wire                  v;
  neat_send #(.N(H2N), .W_V(H_BITS), .SIGNED(0), .DELTA(0), .TH(0), .IW(IW), .W_D(H_BITS + 1)) u_s (
    .clk(clk), .reset(reset), .run(run), .v(h2), .done(done), .bj(m), .bd(hs), .bv(v), .u());

  genvar a;
  generate
    for (a = 0; a < 2; a = a + 1) begin : g_ax
      wire signed [R_BITS-1:0] rm = ro[(a * H2N + m) * R_BITS +: R_BITS];
      wire signed [W_P-1:0]    p  = rm * hs;              // both operands signed: an exact signed product
      wire signed [W_OUT-1:0]  pe = p;                    // sign-extended

      wire gclk;
      neat_icg u_icg (.clk(clk), .en(reset | load | (v & (|rm))), .gclk(gclk));
      reg signed [W_OUT-1:0] acc;
      always @(posedge gclk)
        if (reset | load) acc <= {W_OUT{1'b0}};
        else              acc <= acc + pe;
    end
  endgenerate
  assign out_x = g_ax[0].acc;
  assign out_y = g_ax[1].acc;
endmodule
