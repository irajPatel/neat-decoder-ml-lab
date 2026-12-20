`timescale 1ns/1ps
// neat_ev: the event front end, block A of the plan. Each event of channel c adds the c-th column of the session's
// projection to P running sums, in the same clock edge that accepts the event:
//   acc[p] = sum of Pq[p][c] over the events c of the bin            (golden() in pipeline/gamam_hw.py: acc)
// so the circuit never holds ev_ready low and an event costs the two cycles of the protocol, no more. The sums start
// from 0 after reset and again after the edge that consumes them (clear). No saturation: W_ACC, from
// neat_config.vh, holds every possible sum of the trained weights.
//
// The weights of the event's channel are picked from the P*NCH weights of neat_cfg by an AND-OR over the channels
// (0 for a channel above NCH-1): only the old and the new channel's terms change when ev_ch changes. The P adders
// see a new value only when ev_ch or the sums change, and their registers are clocked only in the cycles that take
// an event, clear, or reset (one clock gate for the block).
module neat_ev #(
  parameter integer NCH    = 96,     // channels
  parameter integer P      = 20,     // projections
  parameter integer P_BITS = 6,      // projection weight, signed
  parameter integer W_ACC  = 9       // a sum, signed
)(
  input  wire                    clk,
  input  wire                    reset,
  input  wire                    take,     // an event is accepted at this clock edge
  input  wire                    clear,    // the sums are consumed at this clock edge: restart from 0
  input  wire [6:0]              ch,       // the event's channel
  input  wire [NCH*P*P_BITS-1:0] pq,       // Pq[p][c] in bits [(c*P + p)*P_BITS +: P_BITS] (neat_cfg)
  output wire [P*W_ACC-1:0]      acc       // acc[p] in bits [p*W_ACC +: W_ACC], signed
);
  localparam integer RW = P * P_BITS;      // the weights of one channel

  // the column of channel ch
  reg [RW-1:0] row;
  integer c;
  always @* begin
    row = {RW{1'b0}};
    for (c = 0; c < NCH; c = c + 1)
      row = row | (pq[c * RW +: RW] & {RW{ch == c}});
  end

  wire gclk;
  neat_icg u_icg (.clk(clk), .en(reset | take | clear), .gclk(gclk));

  genvar p;
  generate
    for (p = 0; p < P; p = p + 1) begin : g_p
      wire signed [P_BITS-1:0] w = row[p * P_BITS +: P_BITS];
      reg  signed [W_ACC-1:0]  s;
      always @(posedge gclk)
        if (reset | clear) s <= {W_ACC{1'b0}};
        else               s <= s + w;            // both signed: w is sign-extended
      assign acc[p * W_ACC +: W_ACC] = s;
    end
  endgenerate
endmodule
