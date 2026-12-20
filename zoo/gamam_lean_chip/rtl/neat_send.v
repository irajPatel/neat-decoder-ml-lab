`timescale 1ns/1ps
// neat_send (LEAN): the sender in front of a layer. golden() in pipeline/gamam_hw.py: the dead-band, Fu and H1u.
//
// DELTA = 1 (layers 1 and 2). It keeps U[j], the value of input j that the layer last took (0 after reset), and
// sends the layer only the inputs that moved by more than TH since then, one per clock cycle:
//   changed[j] = |V[j] - U[j]| > TH          bus: j and d = V[j] - U[j]; the layer adds C[.][j] * d at the next edge
// so the layer's sums are always exactly D + C U. The inputs go in ascending order: pos is the first input not yet
// looked at in this run; the lowest changed j >= pos is sent and pos moves past it. When none is left the run ends
// (`done`): at that edge U[j] takes V[j] for every changed j (one clock gate per input, behind one gate that opens
// once per run), pos returns to 0 and the bus goes idle. V does not change during the run.
// DELTA = 0 (the read-out): no U; the nonzero inputs are sent as they are: changed[j] = V[j] != 0, d = V[j].
//
// Power: the bus (j, d) is a register that changes only when a value is sent and holds it otherwise, so the layer's
// weight ROMs and adders switch once per send and never between sends; the sender's registers are clocked only
// during its run.
module neat_send #(
  parameter integer N      = 100,   // inputs
  parameter integer W_V    = 8,     // bits of an input
  parameter integer SIGNED = 1,     // 1: V is signed (features), 0: unsigned (hidden values)
  parameter integer DELTA  = 1,     // 1: send the changes beyond TH; 0: send the nonzero values
  parameter integer TH     = 0,     // the dead-band (DELTA = 1)
  parameter integer IW     = 7,     // bits of an input index; holds N
  parameter integer W_D    = 9      // bits of d, signed (W_V + 1)
)(
  input  wire                  clk,     // the ungated clock
  input  wire                  reset,
  input  wire                  run,     // the layer's phase
  input  wire [N*W_V-1:0]      v,       // V[j] in bits [j*W_V +: W_V]
  output wire                  done,    // nothing left to send: the run ends at this edge
  output reg  [IW-1:0]         bj,      // bus: the input
  output reg  signed [W_D-1:0] bd,      // bus: its change (DELTA = 1) or its value (DELTA = 0)
  output reg                   bv,      // bus valid: the layer adds at the next edge
  output wire [N*W_V-1:0]      u        // U (read by the test probe); 0 when DELTA = 0
);
  localparam signed [W_D-1:0] THP = TH;
  localparam signed [W_D-1:0] THN = -TH;

  reg  [IW-1:0]    pos;
  wire [N-1:0]     chg;                 // changed[j]
  wire [N-1:0]     cand;                // changed and not yet looked at
  wire [N*W_D-1:0] dall;                // d of every input

  // the U registers are written once per run, at its last edge
  reg  found;
  wire uclk;
  neat_icg u_icg_u (.clk(clk), .en(reset | (run & ~found)), .gclk(uclk));

  genvar j;
  generate
    for (j = 0; j < N; j = j + 1) begin : g_in
      wire [W_V-1:0]        vj = v[j * W_V +: W_V];
      wire signed [W_D-1:0] ve = SIGNED ? {{(W_D - W_V){vj[W_V-1]}}, vj} : {{(W_D - W_V){1'b0}}, vj};
      if (DELTA) begin : g_d
        reg  [W_V-1:0]        uq;
        wire signed [W_D-1:0] ue = SIGNED ? {{(W_D - W_V){uq[W_V-1]}}, uq} : {{(W_D - W_V){1'b0}}, uq};
        wire signed [W_D-1:0] dj = ve - ue;
        assign chg[j] = (dj > THP) | (dj < THN);
        assign dall[j * W_D +: W_D] = dj;
        assign u[j * W_V +: W_V] = uq;
        wire eclk;
        neat_icg u_icg (.clk(uclk), .en(reset | chg[j]), .gclk(eclk));
        always @(posedge eclk) uq <= reset ? {W_V{1'b0}} : vj;
      end else begin : g_v
        assign chg[j] = |vj;
        assign dall[j * W_D +: W_D] = ve;
        assign u[j * W_V +: W_V] = {W_V{1'b0}};
      end
      assign cand[j] = chg[j] & (j >= pos);
    end
  endgenerate

  // the lowest candidate
  reg [IW-1:0] sel;
  integer k;
  always @* begin
    sel = {IW{1'b0}};
    found = 1'b0;
    for (k = N - 1; k >= 0; k = k - 1)
      if (cand[k]) begin sel = k; found = 1'b1; end
  end
  assign done = ~found;
  wire signed [W_D-1:0] dsel = dall[sel * W_D +: W_D];

  wire sclk;
  neat_icg u_icg_s (.clk(clk), .en(reset | run), .gclk(sclk));
  always @(posedge sclk)
    if (reset) begin
      pos <= {IW{1'b0}}; bj <= {IW{1'b0}}; bd <= {W_D{1'b0}}; bv <= 1'b0;
    end else if (found) begin
      pos <= sel + 1'b1; bj <= sel; bd <= dsel; bv <= 1'b1;
    end else begin
      pos <= {IW{1'b0}}; bv <= 1'b0;
    end
endmodule
