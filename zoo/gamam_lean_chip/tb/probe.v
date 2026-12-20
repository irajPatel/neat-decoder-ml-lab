`timescale 1ns/1ps
// probe: a second top module next to the challenge's testbench (tb/tb_neat.v). It reads values inside the decoder
// and writes them to PROBE_FILE, for ravi_gamam/tb/check_probe.py, which compares them with golden():
//   pq <hex> / beta <hex> / ro <hex>   the configuration as the circuit holds it, once, when the window starts
//   acc <P numbers>, z <P numbers>     at the edge that ends the FILT cycle: the bin's event sums, centred
//   s <NK*P numbers>, f <NK*P numbers> at state S_OUT: the filters after the bin's update and the features, in the
//                                      order of golden(): j = P*kidx + p
//   h1 <H1 numbers>, h2 <H2 numbers>   at state S_OUT: the outputs of the trunk's two layers
// A test file, not part of the circuit (it writes a file, which rtl/ may not do). It grows with the steps.
`ifndef PROBE_FILE
  `define PROBE_FILE "probe.txt"
`endif
module probe;
  localparam integer P  = `NEAT_P;
  localparam integer NK = `NEAT_NK;
  localparam integer W  = `NEAT_W_ACC;
  localparam integer FB = `NEAT_F_BITS;
  localparam integer HB = `NEAT_H_BITS;
  localparam integer N1 = `NEAT_H1;
  localparam integer N2 = `NEAT_H2;
  integer f, i;
  reg     dumped;

  // the centred sums and the filter registers, sign-extended to 32 bits
  wire [32*P-1:0]    zv;
  wire [32*NK*P-1:0] sv;
  genvar gp;
  generate
    for (gp = 0; gp < P; gp = gp + 1) begin : g
      assign zv[32 * gp +: 32]            = tb_neat.u_dut.u_fb.g_ch[gp].u_fch.z;
      assign sv[32 * (0 * P + gp) +: 32]  = tb_neat.u_dut.u_fb.g_ch[gp].u_fch.u_f0.s;
      assign sv[32 * (1 * P + gp) +: 32]  = tb_neat.u_dut.u_fb.g_ch[gp].u_fch.u_f1.s;
      assign sv[32 * (2 * P + gp) +: 32]  = tb_neat.u_dut.u_fb.g_ch[gp].u_fch.u_f2.s;
      assign sv[32 * (3 * P + gp) +: 32]  = tb_neat.u_dut.u_fb.g_ch[gp].u_fch.u_f3.s;
      assign sv[32 * (4 * P + gp) +: 32]  = tb_neat.u_dut.u_fb.g_ch[gp].u_fch.u_f4.s;
    end
  endgenerate

  initial begin
    f = $fopen(`PROBE_FILE, "w");
    dumped = 1'b0;
  end
  // the window starts after the configuration load (the testbench toggles rt_marker)
  always @(tb_neat.rt_marker)
    if (!dumped) begin
      $fwrite(f, "pq %h\n", tb_neat.u_dut.pq);
      $fwrite(f, "beta %h\n", tb_neat.u_dut.beta);
      $fwrite(f, "ro %h\n", tb_neat.u_dut.ro);
      dumped = 1'b1;
    end
  always @(posedge tb_neat.clk) begin
    if (tb_neat.u_dut.state == tb_neat.u_dut.S_FILT) begin
      $fwrite(f, "acc");
      for (i = 0; i < P; i = i + 1) $fwrite(f, " %0d", $signed(tb_neat.u_dut.acc[i * W +: W]));
      $fwrite(f, "\nz");
      for (i = 0; i < P; i = i + 1) $fwrite(f, " %0d", $signed(zv[32 * i +: 32]));
      $fwrite(f, "\n");
    end
    if (tb_neat.u_dut.state == tb_neat.u_dut.S_OUT) begin
      $fwrite(f, "s");
      for (i = 0; i < NK * P; i = i + 1) $fwrite(f, " %0d", $signed(sv[32 * i +: 32]));
      $fwrite(f, "\nf");
      for (i = 0; i < NK * P; i = i + 1) $fwrite(f, " %0d", $signed(tb_neat.u_dut.f[i * FB +: FB]));
      $fwrite(f, "\nfu");
      for (i = 0; i < NK * P; i = i + 1) $fwrite(f, " %0d", $signed(tb_neat.u_dut.u_tr.u_s1.u[i * FB +: FB]));
      $fwrite(f, "\nh1u");
      for (i = 0; i < N1; i = i + 1) $fwrite(f, " %0d", tb_neat.u_dut.u_tr.u_s2.u[i * HB +: HB]);
      $fwrite(f, "\nh1");
      for (i = 0; i < N1; i = i + 1) $fwrite(f, " %0d", tb_neat.u_dut.h1[i * HB +: HB]);
      $fwrite(f, "\nh2");
      for (i = 0; i < N2; i = i + 1) $fwrite(f, " %0d", tb_neat.u_dut.h2[i * HB +: HB]);
      $fwrite(f, "\n");
    end
  end
endmodule
