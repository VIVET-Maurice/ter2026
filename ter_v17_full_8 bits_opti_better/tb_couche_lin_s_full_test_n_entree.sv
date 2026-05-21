//  ###################################################################
//  maurice.vivet@ens-paris-saclay.fr pour des questions sur le code
// ##############################################################


`timescale 1ns/1ps

module tb_couche_lin_s_full_test;

  // ============================================================
  // Paramètres globaux
  // ============================================================
  localparam int  N              = 8;
  localparam int  IN             = 784;
  localparam int  L1_OUT         = 128;
  localparam int  L2_OUT         = 64;
  localparam int  L3_OUT         = 10;
  localparam int  NB_VEC         = 300;   
  localparam real CLK_PERIOD_NS  = 10.0;  // période horloge en ns

  // ============================================================
  // Horloge
  // ============================================================
  logic clk = 1'b0;
  always #(CLK_PERIOD_NS / 2.0) clk = ~clk;

  // ============================================================
  // Signaux (entrées et sorties)
  // ============================================================
  logic signed [N-1:0] x_in       [IN];
  logic                rst_n;
  logic                start;
  logic                busy;
  logic                done;

  logic signed [N-1:0] y_out  [L3_OUT];
  logic                sat_l1 [L1_OUT];
  logic                sat_l2 [L2_OUT];
  logic                sat_l3 [L3_OUT];


  

  // ============================================================
  // NN
  // ============================================================
  neural_network_full #(.N(N)) dut (
    .clk        (clk),
    .rst_n      (rst_n),
    .start      (start),
    .x_in       (x_in),
    .y_out      (y_out),
    .sat_l1     (sat_l1),
    .sat_l2     (sat_l2),
    .sat_l3     (sat_l3),
    .busy       (busy),
    .done       (done)
  );

  // ============================================================
  // Tableaux plats pour $readmemh
  // ============================================================
  logic [7:0] flat_x  [NB_VEC * IN];  
  logic [7:0] flat_labels [NB_VEC];
  logic [7:0] flat_outputs [NB_VEC * L3_OUT];

  // ============================================================
  // argmax_out, permet d'avoir la classe de sortie
  // ============================================================
  function automatic int argmax_out(input logic signed [N-1:0] v [L3_OUT]);
    automatic int             best_idx = 0;
    automatic logic signed [N-1:0] best_val = v[0];
    for (int i = 1; i < L3_OUT; i++)
      if (v[i] > best_val) begin
        best_val = v[i];
        best_idx = i;
      end
    return best_idx;
  endfunction

  // ============================================================
  // Statistiques de saturation pour le vecteur courant
  // ============================================================
  task automatic print_sat();
    automatic int n1 = 0, n2 = 0, n3 = 0;
    for (int i = 0; i < L1_OUT; i++) if (sat_l1[i]) n1++;
    for (int i = 0; i < L2_OUT; i++) if (sat_l2[i]) n2++;
    for (int i = 0; i < L3_OUT; i++) if (sat_l3[i]) n3++;
    $display("    SAT  L1:%3d/%0d  L2:%2d/%0d  L3:%1d/%0d",
             n1, L1_OUT, n2, L2_OUT, n3, L3_OUT);
  endtask

  // ============================================================
  // Inference séquentielle sur le batch complet
  // ============================================================
  


  task automatic sequential_inference();
    automatic int   class_pred;
    automatic real  t_start, t_end, latency_ns;
    automatic real  total_ns  = 0.0;
    automatic real  min_ns    = 1e18;
    automatic real  max_ns    = 0.0;
    automatic int   sat_count;
    automatic int   correct_preds = 0;
    automatic int   fd_report;
    automatic int   fd_act1_out;
    automatic int   fd_act2_out;

    $display("\n[INFERENCE SEQUENTIELLE]  %0d vecteurs × %0d entrées", NB_VEC, IN);
    $display("  Periode horloge : %.1f ns", CLK_PERIOD_NS);
    $display("──────────────────────────────────────────────────────────────────");
    $display(" Vec  Classe  Latence(ns)  Logits");
    $display("──────────────────────────────────────────────────────────────────");

    // Chargement du batch complet d'entrées
    $readmemh("inputs_clean.hex", flat_x);
    $readmemh("labels_clean.hex", flat_labels);
    $readmemh("output_clean.hex", flat_outputs);
    
    
    // Ouverture du fichier de rapport
    fd_report = $fopen("inference_report.txt", "w");
    $fdisplay(fd_report, "Rapport d'inférence (N=%0d, Vec=%0d)", N, NB_VEC);
    $fdisplay(fd_report, "========================================");

    fd_act1_out = $fopen("sim_act1_out.hex", "w");
    fd_act2_out = $fopen("sim_act2_out.hex", "w");

    for (int v = 0; v < NB_VEC; v++) begin
      $display("lancement de l'entree numero %0d",v);
      // sync sur front montant + chargement des données
      @(posedge clk);

      for (int i = 0; i < IN; i++)
        x_in[i] = signed'(flat_x[v * IN + i]);

      // start pulse pour déclencher la FSM du réseau
      t_start = $realtime;
      start   = 1'b1;
      @(posedge clk);
      start   = 1'b0;

      // attendre la fin de calcul
      wait (done == 1'b1);
      t_end      = $realtime;
      latency_ns = t_end - t_start;
      total_ns   = total_ns + latency_ns;
      if (latency_ns < min_ns) min_ns = latency_ns;
      if (latency_ns > max_ns) max_ns = latency_ns;

      #1;  

      // Sauvegarde des activations (après ReLU de L1 et L2)
      for (int c = 0; c < L1_OUT; c++) begin
        $fdisplay(fd_act1_out, "%02x", $unsigned(dut.l1_relu[c]));
      end
      for (int c = 0; c < L2_OUT; c++) begin
        $fdisplay(fd_act2_out, "%02x", $unsigned(dut.l2_relu[c]));
      end

      class_pred = argmax_out(y_out);
      if (class_pred == flat_labels[v]) correct_preds++;
      $display("  class_pred: %1d (label: %1d)", class_pred, flat_labels[v]);
      
      for (int c = 0; c < L3_OUT; c++)
        $display("    logit[%0d] = %4d (attendu: %4d)", c, $signed(y_out[c]), $signed(flat_outputs[v * L3_OUT + c]));

          

      // Affichage de chaque résultat
      begin
        automatic string logit_str = "";
        for (int c = 0; c < L3_OUT; c++) begin
          automatic string tmp;
          $sformat(tmp, " %4d", $signed(y_out[c]));
          logit_str = {logit_str, tmp};
        end
        $display(" n°%3d  class_pred: %1d (label: %1d)  latence=%0.1f ns  [%s ]",
                 v, class_pred, flat_labels[v], latency_ns, logit_str);
      end

      if ((v % 16) == 15) print_sat();

    end  // for v

    // Résumé
    $display("──────────────────────────────────────────────────────────────────");
    $display("[RESUME]");
    $display("  Vecteurs traites : %0d", NB_VEC);
    $display("  Précision        : %0d / %0d (%.2f%%)", correct_preds, NB_VEC, (real'(correct_preds) / NB_VEC) * 100.0);
    $display("  Latence / vecteur: min=%.3f ns  max=%.3f ns  moy=%.3f ns",
             min_ns, max_ns, total_ns / real'(NB_VEC));
    $display("  Temps total      : %.3f ns  (%.3f us)",
             total_ns, total_ns / 1000.0);
    $display("  Debit            : %.2f vecteurs/us",
             real'(NB_VEC) / (total_ns / 1000.0));

    // Sauvegarde en fichier
    $fdisplay(fd_report, "Précision        : %0d / %0d (%.2f%%)", correct_preds, NB_VEC, (real'(correct_preds) / NB_VEC) * 100.0);
    $fdisplay(fd_report, "Latence moyenne  : %.3f ns", total_ns / real'(NB_VEC));
    $fdisplay(fd_report, "Nombre de bits N : %0d", N);
    $fclose(fd_report);
    $fclose(fd_act1_out);
    $fclose(fd_act2_out);

  endtask

  initial begin
    $display("=================================================================");
    $display("  TB neural_network_full  –  N=8, 784x128x64x10  sequential");
    $display("=================================================================");

    // Initialisation
    foreach (x_in[i])         x_in[i]          = '0;
    rst_n = 1'b0;
    start = 1'b0;

    // Stabiliser l'horloge
    repeat(2) @(posedge clk);
    rst_n = 1'b1;
    repeat(1) @(posedge clk);

  
    sequential_inference();

    $display("\n=================================================================");
    $display("  FIN DU TESTBENCH");
    $display("=================================================================");
    $finish;
  end

endmodule
