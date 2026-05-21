// ============================================================
//  full_adder
// ============================================================
module full_adder (
  input  logic a,
  input  logic b,
  input  logic c_in,
  output logic sum,
  output logic c_out
);
  always_comb begin
    c_out = (a & b) | (c_in & (a ^ b));
    sum   = c_in ^ (a ^ b);
  end
endmodule


// ============================================================
//  adderN  –  additionneur N bits à propagation de retenue
// ============================================================
module adderN #(parameter int N = 8)(
  input  logic [N-1:0] A,
  input  logic [N-1:0] B,
  output logic [N-1:0] S
);
  logic [N:0] C;
  assign C[0] = 1'b0;

  genvar i;
  generate
    for (i = 0; i < N; i++) begin : loop
      full_adder fa(
        .a    (A[i]),
        .b    (B[i]),
        .c_in (C[i]),
        .sum  (S[i]),
        .c_out(C[i+1])
      );
    end
  endgenerate
endmodule


// ============================================================
//  multiplierN  –  multiplicateur 
// ============================================================
module multiplierN #(parameter int N = 8)(
  input  logic signed [N-1:0]   Am,
  input  logic signed [N-1:0]   Bm,
  output logic signed [2*N-1:0] Sm
);
  assign Sm = Am * Bm;
endmodule


// ============================================================
//  couche_lin_tronq, version avec division pour éviter la
//  saturation
// ============================================================
module couche_lin_tronq #(
    parameter int N     = 8,
    parameter int I     = 784,
    parameter int O     = 126,
    parameter int MULT  = 1,
    parameter int SHIFT = 9,
    parameter int RELU  = 0
)(
    input  logic signed [N-1:0] v      [I],
    input  logic signed [N-1:0] A      [O][I],
    input  logic signed [31:0]  bias   [O],
    output logic signed [N-1:0] s_out  [O],
    output logic                sat_out[O]
);

  localparam int PROD_W = 2 * N;

  localparam int ACC_W  = PROD_W + $clog2(I) + 1; //log base 2 pour 
  // avoir le nombre de bit en plus quand on rajoute I terme

  genvar o, j;
  generate
    for (o = 0; o < O; o++) begin : gen_o

      // Produits
      logic signed [PROD_W-1:0] prod [I];
      for (j = 0; j < I; j++) begin : gen_mul
        multiplierN #(.N(N)) mul_inst (
          .Am(A[o][j]),
          .Bm(v[j]),
          .Sm(prod[j])
        );
      end

      // Additions
      logic signed [ACC_W-1:0] partial [I+1];
      assign partial[0] = '0;

      for (j = 0; j < I; j++) begin : gen_add
        logic signed [ACC_W-1:0] prod_ext;
        // Extension de signe explicite : (ACC_W - PROD_W) bits de signe
        assign prod_ext = {{(ACC_W - PROD_W){prod[j][PROD_W-1]}}, prod[j]};
        assign partial[j+1] = partial[j] + prod_ext;
      end


      localparam int MULT_W = 12; 

    logic signed [ACC_W-1:0] bias_ext;
    assign bias_ext = $signed(bias[o]);

    logic signed [ACC_W-1:0] biased_acc;
    assign biased_acc = partial[I] + bias_ext;
      
      logic signed [ACC_W-1:0] post_relu_acc;
    assign post_relu_acc = (RELU && biased_acc[ACC_W-1]) ? '0 : biased_acc;

      logic signed [ACC_W+MULT_W-1:0] scaled_acc;
      assign scaled_acc = post_relu_acc * $signed(MULT);

      logic signed [ACC_W-1:0] shifted;
      localparam int ROUND_BIAS_INT = (SHIFT > 0) ? (1 << (SHIFT - 1)) : 0;
      logic signed [ACC_W+MULT_W-1:0] round_bias;
      assign round_bias = $signed(ROUND_BIAS_INT);
      assign shifted = (SHIFT > 0)
                     ? ((scaled_acc + (scaled_acc[ACC_W+MULT_W-1] ? -round_bias : round_bias)) >>> SHIFT)
                     : scaled_acc;

      // bits de saturation
      always_comb begin
        if (shifted > $signed({{(ACC_W-N){1'b0}}, {1'b0, {(N-1){1'b1}}}})) begin
          // shifted > +127
          s_out[o]   = {1'b0, {(N-1){1'b1}}};   // +127
          sat_out[o] = 1'b1;
        end else if (shifted < $signed({{(ACC_W-N){1'b1}}, {1'b1, {(N-1){1'b0}}}})) begin
          // shifted < -128
          s_out[o]   = {1'b1, {(N-1){1'b0}}};   // -128
          sat_out[o] = 1'b1;
        end else begin
          s_out[o]   = shifted[N-1:0];
          sat_out[o] = 1'b0;
        end
      end

    end : gen_o
  endgenerate
endmodule


// ============================================================
// Fonction relu
// ============================================================
module relu_layer #(
    parameter int N = 8,
    parameter int S = 126
)(
    input  logic signed [N-1:0] in_data  [S],
    output logic signed [N-1:0] out_data [S]
);
  genvar i;
  generate
    for (i = 0; i < S; i++) begin : gen_relu
      assign out_data[i] = (in_data[i][N-1]) ? '0 : in_data[i];
    end
  endgenerate
endmodule


// ============================================================
//  neural_network_full  –  784 => 126=>64=>10
//  Entrée     : x_in [784] (int8) 
//  Poids/Biais: chargés en interne depuis les fichiers .hex
//  Sortie     : y_out [10] (int8)
//  Saturation : sat_l1[128], sat_l2[64], sat_l3[10]
// ============================================================
`include "config.sv" // pour les paramètres de quantification 

module neural_network_full #(
    parameter int N = `N_BITS
)(
    input  logic signed [N-1:0] x_in       [784],
    output logic signed [N-1:0] y_out      [10],
    output logic                sat_l1     [128],
    output logic                sat_l2     [64],
    output logic                sat_l3     [10]
);

  localparam int IN     = 784;
  localparam int L1_OUT = 128;
  localparam int L2_OUT = 64;
  localparam int L3_OUT = 10;

  logic signed [N-1:0]  weights_L1 [L1_OUT][IN];
  logic signed [N-1:0]  weights_L2 [L2_OUT][L1_OUT];
  logic signed [N-1:0]  weights_L3 [L3_OUT][L2_OUT];
  logic signed [31:0]   biases_L1  [L1_OUT];
  logic signed [31:0]   biases_L2  [L2_OUT];
  logic signed [31:0]   biases_L3  [L3_OUT];

  logic [15:0] flat_w1 [L1_OUT * IN];
  logic [15:0] flat_w2 [L2_OUT * L1_OUT];
  logic [15:0] flat_w3 [L3_OUT * L2_OUT];
  logic [31:0] flat_b1 [L1_OUT];
  logic [31:0] flat_b2 [L2_OUT];
  logic [31:0] flat_b3 [L3_OUT];

  initial begin : init_weights_and_biases
    $readmemh("weights_l1.hex", flat_w1);
    $readmemh("weights_l2.hex", flat_w2);
    $readmemh("weights_l3.hex", flat_w3);
    $readmemh("biases_l1.hex",  flat_b1);
    $readmemh("biases_l2.hex",  flat_b2);
    $readmemh("biases_l3.hex",  flat_b3);

    for (int o = 0; o < L1_OUT; o++) begin
      for (int i = 0; i < IN; i++) begin
        weights_L1[o][i] = signed'(flat_w1[o * IN + i]);
      end
      biases_L1[o] = signed'(flat_b1[o]);
    end

    for (int o = 0; o < L2_OUT; o++) begin
      for (int i = 0; i < L1_OUT; i++) begin
        weights_L2[o][i] = signed'(flat_w2[o * L1_OUT + i]);
      end
      biases_L2[o] = signed'(flat_b2[o]);
    end

    for (int o = 0; o < L3_OUT; o++) begin
      for (int i = 0; i < L2_OUT; i++) begin
        weights_L3[o][i] = signed'(flat_w3[o * L2_OUT + i]);
      end
      biases_L3[o] = signed'(flat_b3[o]);
    end
  end

  // ── Couche 1 relu
  logic signed [N-1:0] l1_relu [128];
  couche_lin_tronq #(.N(N), .I(784), .O(128), .MULT(`MULT_L1), .SHIFT(`SHIFT_L1), .RELU(1)) layer1 (
    .v(x_in), .A(weights_L1), .bias(biases_L1), .s_out(l1_relu), .sat_out(sat_l1)
  );

  // ── Couche 2 relu
  logic signed [N-1:0] l2_relu [64];
  couche_lin_tronq #(.N(N), .I(128), .O(64), .MULT(`MULT_L2), .SHIFT(`SHIFT_L2), .RELU(1)) layer2 (
    .v(l1_relu), .A(weights_L2), .bias(biases_L2), .s_out(l2_relu), .sat_out(sat_l2)
  );

  // Couche 3 sans relu
  couche_lin_tronq #(.N(N), .I(64), .O(10), .MULT(`MULT_L3), .SHIFT(`SHIFT_L3), .RELU(0)) layer3 (
    .v(l2_relu), .A(weights_L3), .bias(biases_L3), .s_out(y_out), .sat_out(sat_l3)
  );

endmodule
