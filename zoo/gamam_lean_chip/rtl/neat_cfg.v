`timescale 1ns/1ps
// neat_cfg: the numbers of one session, written once after reset through the configuration port and then held in
// flip-flops while the circuit decodes (the clock stops between bins; nothing is refreshed).
//
// Memory map (the image rtl/gen/<session>/neat_weights.hex, written by pipeline/generate.py), 32-bit words:
//   0 .. NCH*WPC-1            projection Pq: word WPC*c + w holds Pq[PER_P*w + i][c] in bits [P_BITS*i +: P_BITS]
//   A_BETA .. A_BETA+P-1      beta[p], two's complement (only the low W_BETA bits are kept: |beta| fits)
//   A_RO .. A_RO+2*WPA-1      read-out R: word A_RO + WPA*a + w holds R[a][PER_R*w + i] in bits [R_BITS*i +: R_BITS]
// With the formats of neat_config.vh (6-bit projection, 8-bit read-out): 384 + 20 + 24 = 428 words.
//
// One clock gate per word (as in the challenge's baseline): a word's flip-flops get exactly one clock edge in the
// whole run, the one that writes the word. All word gates sit behind one gate that runs only while cfg_valid is 1,
// so while the circuit decodes, no clock reaches this block at all. A word is written in one cycle; the port is
// always ready. Words at other addresses are ignored.
//
// The outputs are flat vectors, element e in bits [e*W +: W]:
//   pq    element c*P + p = Pq[p][c] (the P weights of channel c side by side), signed P_BITS
//   beta  element p = beta[p], signed W_BETA
//   ro    element a*H2 + m = R[a][m], signed R_BITS
module neat_cfg #(
  parameter integer NCH    = 96,     // channels
  parameter integer P      = 20,     // projections
  parameter integer P_BITS = 6,      // projection weight
  parameter integer W_BETA = 17,     // centring constant
  parameter integer H2     = 48,     // inputs of the read-out
  parameter integer R_BITS = 8       // read-out weight
)(
  input  wire                    clk,
  input  wire                    cfg_valid,
  input  wire [15:0]             cfg_addr,
  input  wire [31:0]             cfg_data,
  output wire [NCH*P*P_BITS-1:0] pq,
  output wire [P*W_BETA-1:0]     beta,
  output wire [2*H2*R_BITS-1:0]  ro
);
  localparam integer PER_P  = 32 / P_BITS;                 // projection weights per word (5)
  localparam integer WPC    = (P + PER_P - 1) / PER_P;     // words per channel (4)
  localparam integer A_BETA = NCH * WPC;                   // first beta word (384)
  localparam integer PER_R  = 32 / R_BITS;                 // read-out weights per word (4)
  localparam integer WPA    = (H2 + PER_R - 1) / PER_R;    // read-out words per axis (12)
  localparam integer A_RO   = A_BETA + P;                  // first read-out word (404)

  wire wr_clk;                                             // runs only while words arrive
  neat_icg u_icg_wr (.clk(clk), .en(cfg_valid), .gclk(wr_clk));

  genvar c, w, i, p, a;
  generate
    // projection: WPC words per channel
    for (c = 0; c < NCH; c = c + 1) begin : g_ch
      for (w = 0; w < WPC; w = w + 1) begin : g_w
        wire wclk;
        reg  [PER_P*P_BITS-1:0] q;
        neat_icg u_icg (.clk(wr_clk), .en(cfg_addr == c * WPC + w), .gclk(wclk));
        always @(posedge wclk) q <= cfg_data[PER_P*P_BITS-1:0];
        for (i = 0; i < PER_P; i = i + 1) begin : g_f
          if (w * PER_P + i < P) begin : g_use
            assign pq[(c * P + w * PER_P + i) * P_BITS +: P_BITS] = q[i * P_BITS +: P_BITS];
          end
        end
      end
    end
    // beta: one word per projection
    for (p = 0; p < P; p = p + 1) begin : g_beta
      wire wclk;
      reg  [W_BETA-1:0] q;
      neat_icg u_icg (.clk(wr_clk), .en(cfg_addr == A_BETA + p), .gclk(wclk));
      always @(posedge wclk) q <= cfg_data[W_BETA-1:0];
      assign beta[p * W_BETA +: W_BETA] = q;
    end
    // read-out: WPA words per axis
    for (a = 0; a < 2; a = a + 1) begin : g_ax
      for (w = 0; w < WPA; w = w + 1) begin : g_w
        wire wclk;
        reg  [PER_R*R_BITS-1:0] q;
        neat_icg u_icg (.clk(wr_clk), .en(cfg_addr == A_RO + a * WPA + w), .gclk(wclk));
        always @(posedge wclk) q <= cfg_data[PER_R*R_BITS-1:0];
        for (i = 0; i < PER_R; i = i + 1) begin : g_f
          if (w * PER_R + i < H2) begin : g_use
            assign ro[(a * H2 + w * PER_R + i) * R_BITS +: R_BITS] = q[i * R_BITS +: R_BITS];
          end
        end
      end
    end
  endgenerate
endmodule
