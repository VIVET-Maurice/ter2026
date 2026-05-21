// ###############################################################
//  précision à 55%, surement un problème sur la 3ème couche, à vérifier
//  les poids de la 3ème couche sont plus grands que les autres, il faudrait peut-être augmenter SHIFT pour cette couche
//  maurice.vivet@ens-paris-saclay.fr pour des questions sur le code
// ##############################################################



// ============================================================
//  couche_lin_tronq
// ============================================================
module couche_lin_tronq #(
    parameter int N     = 8,
    parameter int I     = 784,
    parameter int O     = 126,
    parameter int MULT  = 1,
    parameter int SHIFT = 9,
    parameter int RELU  = 0,
    parameter int P     = 8
)(
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     start,
    input  logic signed [N-1:0]      v      [I],
    input  logic signed [N-1:0]      A      [O][I],
    input  logic signed [31:0]       bias   [O],
    output logic signed [N-1:0]      s_out  [O],
    output logic                     sat_out[O],
    output logic                     busy,
    output logic                     done
);

  localparam int PROD_W     = 2 * N;
  localparam int ACC_W      = PROD_W + $clog2(I) + 1;
  localparam int MULT_W     = 32;
  localparam int ROW_BLOCKS = (O + P - 1) / P;
  localparam int COL_BLOCKS = (I + P - 1) / P;
  
  localparam int RB_W = (ROW_BLOCKS <= 1) ? 1 : $clog2(ROW_BLOCKS);
  localparam int CB_W = (COL_BLOCKS <= 1) ? 1 : $clog2(COL_BLOCKS);
  localparam int R_W  = (P <= 1) ? 1 : $clog2(P);
  localparam int C_W  = (P <= 1) ? 1 : $clog2(P);

  localparam logic signed [ACC_W-1:0] SAT_MAX =
      $signed({{(ACC_W-N){1'b0}}, {1'b0, {(N-1){1'b1}}}});
  localparam logic signed [ACC_W-1:0] SAT_MIN =
      $signed({{(ACC_W-N){1'b1}}, {1'b1, {(N-1){1'b0}}}});

  typedef enum logic [2:0] {
    S_IDLE,
    S_CLR_ACC,
    S_MAC_BLOCK,
    S_WRITE_ROW,
    S_NEXT_RB,
    S_DONE
  } state_t;

  state_t state;

  logic [RB_W-1:0] rb;
  logic [CB_W-1:0] cb;
  logic [R_W-1:0]  wr; // index de la ligne dans le bloc en cours d'écriture

  logic signed [ACC_W-1:0] acc_blk [P-1:0]; // Accumulateurs partiels pour chaque ligne du bloc

  logic signed [N-1:0]     A_sub [P-1:0][P-1:0];
  logic signed [N-1:0]     v_sub [P-1:0];
  logic signed [2*N-1:0]   y_sub [P-1:0]; // Résultat de la multiplication matrice-vecteur pour un bloc

  MatrixMult #(
    .I(P),
    .O(P),
    .N(N)
  ) mv_block (
    .vect_i(v_sub),
    .mat(A_sub),
    .vect_o(y_sub)
  );

  logic signed [ACC_W-1:0]         acc_sel;
  logic signed [ACC_W-1:0]         bias_ext;
  logic signed [ACC_W-1:0]         biased_acc;
  logic signed [ACC_W-1:0]         post_relu_acc;
  logic signed [ACC_W+MULT_W-1:0]  scaled_acc;
  logic signed [ACC_W+MULT_W-1:0]  round_bias;
  logic signed [ACC_W-1:0]         shifted;
  logic signed [N-1:0]             out_val_next;
  logic                            out_sat_next;

  int g_r_wr;
  
  always_comb begin
    for (int r = 0; r < P; r++) begin
      automatic int g_r = rb * P + r;
      for (int c = 0; c < P; c++) begin
        automatic int g_c = cb * P + c;
        if (g_r < O && g_c < I) 
          A_sub[r][c] = A[g_r][g_c];
        else 
          A_sub[r][c] = '0;
      end
    end
    //
    for (int c = 0; c < P; c++) begin
      automatic int g_c = cb * P + c;
      if (g_c < I) 
        v_sub[c] = v[g_c];
      else 
        v_sub[c] = '0;
    end

    g_r_wr = rb * P + wr;
    if (g_r_wr < O) begin
      acc_sel  = acc_blk[wr];
      bias_ext = $signed(bias[g_r_wr]);
    end else begin
      acc_sel  = '0;
      bias_ext = '0;
    end
    biased_acc    = acc_sel + bias_ext;
    post_relu_acc = (RELU && biased_acc[ACC_W-1]) ? '0 : biased_acc;
  
  scaled_acc    = post_relu_acc * $signed(MULT);

    if (SHIFT > 0) begin
      round_bias = $signed(1 <<< (SHIFT - 1));
      shifted    = (scaled_acc + (scaled_acc[ACC_W+MULT_W-1] ? -round_bias : round_bias)) >>> SHIFT;
    end else begin
      round_bias = '0;
      shifted    = scaled_acc[ACC_W-1:0];
    end
    if (shifted > SAT_MAX) begin
      out_val_next = {1'b0, {(N-1){1'b1}}};

      out_sat_next = 1'b1;
    end else if (shifted < SAT_MIN) begin
      out_val_next = {1'b1, {(N-1){1'b0}}};
      out_sat_next = 1'b1;
    end else begin
      out_val_next = shifted[N-1:0];
      out_sat_next = 1'b0;
    end
  end

  integer i;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state <= S_IDLE;
      rb    <= '0;
      cb    <= '0;

      wr    <= '0;
      busy  <= 1'b0;
      done  <= 1'b0;



      for (i = 0; i < P; i++) begin
        acc_blk[i] <= '0;
      end
      for (i = 0; i < O; i++) begin
        s_out[i]   <= '0;
        sat_out[i] <= 1'b0;
      end
    end else begin
      done <= 1'b0;

      case (state)
        // Attente du signal de départ et init
        S_IDLE: begin
          busy <= 1'b0;
          if (start) begin
            busy  <= 1'b1;
            rb    <= '0;

            cb    <= '0;
            wr    <= '0;
            state <= S_CLR_ACC;
          end
        end
        // init des accumulateurs
        S_CLR_ACC: begin
          for (i = 0; i < P; i++) begin
            acc_blk[i] <= '0;

          end
          cb    <= '0;
          state <= S_MAC_BLOCK;
        end
        //Calul produit matriciel des sous-blocs
        S_MAC_BLOCK: begin
          for (i = 0; i < P; i++) begin
            acc_blk[i] <= acc_blk[i] + {{(ACC_W - 2*N){y_sub[i][2*N-1]}}, y_sub[i]}; //extension de signe et accumulation
          end
          if (cb == COL_BLOCKS-1) begin
            wr    <= '0;
            state <= S_WRITE_ROW;
          end else begin
            cb    <= cb + 1'b1;
          end
        end
        //relu, saturation, quantification et écriture du résultat final du bloc dans s_out
        S_WRITE_ROW: begin
          if (g_r_wr < O) begin
            s_out[g_r_wr]   <= out_val_next;
            sat_out[g_r_wr] <= out_sat_next;
          end

          if (wr == P-1) begin
            state <= S_NEXT_RB;
          end else begin
            wr    <= wr + 1'b1;
          end
        end
        // Passage au bloc de lignes suivant ou fin si tous les blocs ont été traités
        S_NEXT_RB: begin
          if (rb == ROW_BLOCKS-1) begin
            state <= S_DONE;
          end else begin
            rb    <= rb + 1'b1;
            state <= S_CLR_ACC;
          end
        end
        //fin
        S_DONE: begin
          busy <= 1'b0;
          done <= 1'b1;
          if (!start) begin
            state <= S_IDLE;
          end
        end

        default: state <= S_IDLE;
      endcase
    end
  end
endmodule



module Adder1bit (
    input a,
    input b,
    input c_in,
    output o,
    output c_out
);
    assign o = a ^ b ^ c_in;
    assign c_out = (a & b) | (a & c_in) | (b & c_in);
endmodule

module FullAdder #(parameter N=8) (
    input [N-1:0] a, 
    input [N-1:0] b,
    output reg [N-1:0] o
);
    wire c;
    wire [N-2:0] carryovers;
  
    Adder1bit adder1 (a[0], b[0], 1'b0, o[0], carryovers[0]);
    Adder1bit adderN (a[N-1], b[N-1], carryovers[N-2], o[N-1], c);

    genvar i;
    generate
        for(i = 1; i < N - 1; i = i + 1) begin
            Adder1bit adderi (a[i], b[i], carryovers[i-1], o[i], carryovers[i]);
        end
    endgenerate
endmodule

module Multiplier #(parameter N=8) (
    input [N-1:0] a, 
    input [N-1:0] b,
    output reg [2*N-1:0] o
);
    wire [N-1:0][2*N-1:0] p; // Products
    wire [N-3:0][2*N-1:0] s; // Sums

    assign p[0] = {{(N-1){1'b0}}, 1'b1, ~(a[N-1] & b[0]), a[N-2:0] & {(N-1){b[0]}}};
    assign p[N-1] = {1'b1, (a[N-1] & b[N-1]), ~(a[N-2:0] & {(N-1){b[N-1]}}), {(N-1){1'b0}}};

    FullAdder #(2*N) fadder1 (p[0], p[1], s[0]);
    FullAdder #(2*N) fadder2 (p[N-1], s[N-3], o);

    genvar i;
    generate
        for(i = 1; i < N - 1; i = i + 1) begin
            assign p[i] = {{(N-i){1'b0}}, ~(a[N-1] & b[i]), a[N-2:0] & {(N-1){b[i]}}, {(i){1'b0}}};
        end

        for(i = 2; i < N - 1; i = i + 1) begin
            FullAdder #(2*N) fadderi (p[i], s[i-2], s[i-1]);
        end
    endgenerate
endmodule

module MatrixMult #(parameter I=2, O=2, N=3) (
    input logic signed [N-1:0] vect_i [I-1:0],
    input logic signed [N-1:0] mat [O-1:0][I-1:0],
    output logic signed [2*N-1:0] vect_o [O-1:0]
);
    wire [O-1:0][I-1:0][2*N-1:0] prod;
    wire [O-1:0][I-2:0][2*N-1:0] add;
    
    genvar i, j;
    generate
        for(i = 0; i < O; i = i + 1) begin
            assign add[i][0] = prod[i][0];

            for(j = 0; j < I; j = j + 1) begin
                Multiplier #(N) multj (vect_i[j], mat[i][j], prod[i][j]);  
            end

            for(j = 1; j < I - 1; j = j + 1) begin
                FullAdder #(2*N) adderj (add[i][j-1], prod[i][j], add[i][j]);
            end

            FullAdder #(2*N) adder (add[i][I-2], prod[i][I-1], vect_o[i]);
        end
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
//  neural_network_full  –  784 => 128=>64=>10
// ============================================================
module neural_network_full #(
    parameter int N = 8
)(
  input  logic                     clk,
  input  logic                     rst_n,
  input  logic                     start,
  input  logic signed [N-1:0]      x_in       [784],
  output logic signed [N-1:0]      y_out      [10],
  output logic                     sat_l1     [128],
  output logic                     sat_l2     [64],
  output logic                     sat_l3     [10],
  output logic                     busy,
  output logic                     done
);

  localparam int IN     = 784;
  localparam int L1_REAL_OUT = 126;
  localparam int L1_OUT = 128;
  localparam int L2_IN  = L1_OUT;
  localparam int L2_OUT = 64;
  localparam int L3_OUT = 10;

  logic signed [N-1:0]  weights_L1 [L1_OUT][IN];
  logic signed [N-1:0]  weights_L2 [L2_OUT][L2_IN];
  logic signed [N-1:0]  weights_L3 [L3_OUT][L2_OUT];
  logic signed [31:0]   biases_L1  [L1_OUT];
  logic signed [31:0]   biases_L2  [L2_OUT];
  logic signed [31:0]   biases_L3  [L3_OUT];

  logic [7:0]  flat_w1 [L1_REAL_OUT * IN];
  logic [7:0]  flat_w2 [L2_OUT * L2_IN];
  logic [7:0]  flat_w3 [L3_OUT * L2_OUT];
  logic [31:0] flat_b1 [L1_REAL_OUT];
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
        weights_L1[o][i] = '0;
      end
      biases_L1[o] = '0;
    end

    for (int o = 0; o < L1_OUT; o++) begin
      if (o < L1_REAL_OUT) begin
        for (int i = 0; i < IN; i++) begin
          weights_L1[o][i] = signed'(flat_w1[o * IN + i]);
        end
        biases_L1[o] = signed'(flat_b1[o]);
      end
    end

    for (int o = 0; o < L2_OUT; o++) begin
      for (int i = 0; i < L2_IN; i++) begin
        weights_L2[o][i] = signed'(flat_w2[o * L2_IN + i]);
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

  logic signed [N-1:0] l1_relu [L1_OUT];
  logic start_l1, start_l2, start_l3;
  logic busy_l1, busy_l2, busy_l3;
  logic done_l1, done_l2, done_l3;

  typedef enum logic [2:0] {
    NN_IDLE,
    NN_WAIT_L1,
    NN_WAIT_L2,
    NN_WAIT_L3,
    NN_DONE
  } nn_state_t;
  nn_state_t nn_state;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      nn_state  <= NN_IDLE;
      start_l1  <= 1'b0;
      start_l2  <= 1'b0;
      start_l3  <= 1'b0;
      busy      <= 1'b0;
      done      <= 1'b0;
    end else begin
      start_l1 <= 1'b0;
      start_l2 <= 1'b0;
      start_l3 <= 1'b0;
      done     <= 1'b0;
   
      case (nn_state)
        NN_IDLE: begin // Attente du signal de départ
          busy <= 1'b0;
          if (start) begin
            busy     <= 1'b1;
            start_l1 <= 1'b1;
            nn_state <= NN_WAIT_L1;
          end
        end

        NN_WAIT_L1: begin // Attente de la fin du calcul de la première couche
          if (done_l1) begin
            start_l2 <= 1'b1;
            nn_state <= NN_WAIT_L2;
          end
        end

        NN_WAIT_L2: begin // Attente de la fin du calcul de la deuxième couche
          if (done_l2) begin
            start_l3 <= 1'b1;
            nn_state <= NN_WAIT_L3;
          end
        end

        NN_WAIT_L3: begin // Attente de la fin du calcul de la troisième couche
          if (done_l3) begin
            busy     <= 1'b0;
            done     <= 1'b1;
            nn_state <= NN_DONE;
          end
        end

        NN_DONE: begin // Attente de la remise à zéro du signal de départ pour revenir à l'état d'attente
          if (!start) begin
            nn_state <= NN_IDLE;
          end
        end

        default: begin  // Sécurité : retour à l'état d'attente en cas d'état invalide
          nn_state <= NN_IDLE;
        end
      endcase
    end
  end

  couche_lin_tronq #(.N(N), .I(IN), .O(L1_OUT), .MULT(1), .SHIFT(16), .RELU(1), .P(8)) layer1 (
    .clk(clk), .rst_n(rst_n), .start(start_l1),
    .v(x_in), .A(weights_L1), .bias(biases_L1), .s_out(l1_relu), .sat_out(sat_l1),
    .busy(busy_l1), .done(done_l1)
  );

  logic signed [N-1:0] l2_relu [L2_OUT];
  couche_lin_tronq #(.N(N), .I(L2_IN), .O(L2_OUT), .MULT(237), .SHIFT(16), .RELU(1), .P(8)) layer2 (
    .clk(clk), .rst_n(rst_n), .start(start_l2),
    .v(l1_relu), .A(weights_L2), .bias(biases_L2), .s_out(l2_relu), .sat_out(sat_l2),
    .busy(busy_l2), .done(done_l2)
  );

  couche_lin_tronq #(.N(N), .I(L2_OUT), .O(L3_OUT), .MULT(266), .SHIFT(16), .RELU(0), .P(8)) layer3 (
    .clk(clk), .rst_n(rst_n), .start(start_l3),
    .v(l2_relu), .A(weights_L3), .bias(biases_L3), .s_out(y_out), .sat_out(sat_l3),
    .busy(busy_l3), .done(done_l3)
  );

endmodule
