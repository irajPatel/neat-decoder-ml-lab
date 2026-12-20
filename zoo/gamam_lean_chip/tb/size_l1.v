`timescale 1ns/1ps
// size_l1: layer 1 alone (the 96 neurons of neat_trunk's g_l1 and the feature broadcast), for the size check of
// tb/size_check.sh. A test file, not part of the circuit: the same instances as in rtl/neat_trunk.v.
module size_l1 #(parameter integer NF = 100, H1N = 96, F_BITS = 8, H_BITS = 8, C_BITS = 4, W_A1 = 16, IW = 7)(
  input  wire                  clk, reset, load, run1,
  input  wire [IW-1:0]         cnt,
  input  wire [NF*F_BITS-1:0]  f,
  output wire [H1N*H_BITS-1:0] h1
);
`include "neat_weights.vh"
  localparam integer W_X = F_BITS + 1;
  wire signed [F_BITS-1:0] fj  = f[cnt * F_BITS +: F_BITS];
  wire signed [W_X-1:0]    fje = fj;
  wire signed [W_X-1:0]    x1  = run1 ? fje : {W_X{1'b0}};
  genvar i;
  generate
    for (i = 0; i < H1N; i = i + 1) begin : g_l1
      neat_nrn #(.N(NF), .IW(IW), .C_BITS(C_BITS), .W_X(W_X), .W_A(W_A1), .H_BITS(H_BITS),
                 .ROW(NEAT_C1[i * NF * C_BITS +: NF * C_BITS]), .D(NEAT_D1[i * W_A1 +: W_A1]),
                 .E(NEAT_E1[i * 4 +: 4])) u_n (
        .clk(clk), .reset(reset), .load(load), .run(run1), .idx(cnt), .x(x1), .h(h1[i * H_BITS +: H_BITS]));
    end
  endgenerate
endmodule
