`timescale 1ns/1ps
// neat_icg: one integrated clock gate. gclk follows clk while en is 1. en is latched while clk is low, so gclk has
// no glitches: en may change at any time in the low half of the clock, never in the high half.
//
// Under synthesis (NEAT_SYNTH, defined by the flow) it is the sky130 cell sky130_fd_sc_hd__dlclkp_1, the only clock
// gate that the power measurement knows (TIPS.md, "Every register on clk"). In simulation the same behaviour in two
// lines. Adapted from the clock gate model of the challenge's baseline (submissions/baseline/rtl/neat_clkgate.v,
// Apache-2.0); here a module instead of a macro, so that every file can use it.
module neat_icg (
  input  wire clk,     // the clock to gate
  input  wire en,      // 1: pass the next clock pulse
  output wire gclk     // the gated clock
);
`ifdef NEAT_SYNTH
  sky130_fd_sc_hd__dlclkp_1 u_cell (.CLK(clk), .GATE(en), .GCLK(gclk));
`else
  reg en_l;
  always @* if (!clk) en_l = en;       // a latch, transparent while the clock is low
  assign gclk = clk & en_l;
`endif
endmodule
