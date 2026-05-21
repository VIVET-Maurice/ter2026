import argparse
import os

def to_hex8(val_int):
    """Convertit un entier signé ou non en hex 2 chars (masque 8 bits)."""
    return f"{val_int & 0xFF:02x}"

def to_hex32(val_int):
    """Convertit un entier signé en hex 8 chars (complément à 2, 32 bits)."""
    return f"{val_int & 0xFFFFFFFF:08x}"

def read_int_file(filepath):
    """Lit un fichier int : index,hex,dec  → liste d'int."""
    values = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or line == '--':
                continue
            parts = line.split(',')
            if len(parts) >= 3:
                values.append(int(parts[2]))
    return values

def read_quantized_biases_file(filepath):
    """Lit le fichier combiné qat_*bit_quantized_biases.hex et retourne (b1, b2, b3)."""
    b1, b2, b3 = [], [], []
    current_layer = 1
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line == '--':
                continue
            if line.startswith('# layer2/'):
                current_layer = 2
                continue
            if line.startswith('# layer3/'):
                current_layer = 3
                continue
            if line.startswith('#'):
                continue
            parts = line.split(',')
            if len(parts) >= 3:
                v = int(parts[2])
                if current_layer == 1:
                    b1.append(v)
                elif current_layer == 2:
                    b2.append(v)
                elif current_layer == 3:
                    b3.append(v)
    return b1, b2, b3

def read_float32_file(filepath):
    """Lit un fichier dtype=float32 : index,hex8,float → liste de float."""
    values = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or line == '--':
                continue
            parts = line.split(',')
            if len(parts) >= 3:
                values.append(float(parts[2]))
    return values

def clip8(v):
    return max(-128, min(127, v))

def process_file(in_dir, in_bits, w_bits, out_dir):
    print(f"Processing inputs: {in_bits}bit, weights: {w_bits}bit...")

    def find_file(*candidates):
        for c in candidates:
            if os.path.exists(c):
                return c
        raise FileNotFoundError(f"Aucun fichier trouvé parmi : {candidates}")

    # ── 1. Inputs (dtype=int8, déjà quantifiés, pas de mise à l'échelle) ───
    input_file = find_file(
        os.path.join(in_dir, f"results_int{in_bits}/inputs.hex"),
        os.path.join(in_dir, f"golden_inputs_{in_bits}bit.hex")
    )
    inputs = read_int_file(input_file)
    with open(os.path.join(out_dir, "inputs_clean.hex"), 'w') as f:
        for v in inputs:
            f.write(f"{to_hex8(v)}\n")
    print(f"  inputs  : {len(inputs)} valeurs  → inputs_clean.hex")

    # ── 2. Labels : dérivés depuis argmax(outputs) du dataset courant ─────────
    # On ne lit PAS un fichier labels séparé (absent) : on calcule l'argmax
    # des logits de référence pour obtenir la classe prédite par le modèle Python.

    # ── 3. Poids ─────────────────────────────────────────────────────────────
    # Toujours écrits en 16-bit hex (4 chiffres) :
    #   - Pour N=4 ou N=8 : les valeurs tiennent dans 8-bit, le zero-extend
    #     vers 16-bit est inoffensif car le DUT tronque à [N-1:0] à l'assignation.
    #   - Pour N=16 : les valeurs 16-bit (ex: 17084) sont encodées intégralement.
    def to_hex16(v):
        return f"{v & 0xFFFF:04x}"

    w1_f = os.path.join(in_dir, f"results_int{w_bits}/layer1_W.hex")
    w2_f = os.path.join(in_dir, f"results_int{w_bits}/layer2_W.hex")
    w3_f = os.path.join(in_dir, f"results_int{w_bits}/layer3_W.hex")
    
    if os.path.exists(w1_f):
        w1 = read_int_file(w1_f)
        w2 = read_int_file(w2_f)
        w3 = read_int_file(w3_f)
    else:
        weight_file = find_file(
            os.path.join(in_dir, f"qat_{w_bits}bit_quantized_weights.hex")
        )
        w1, w2, w3 = [], [], []
        current_layer = 1
        with open(weight_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line == '--':
                    continue
                if line.startswith('# layer2/W'):
                    current_layer = 2; continue
                elif line.startswith('# layer3/W'):
                    current_layer = 3; continue
                elif line.startswith('#'):
                    continue
                parts = line.split(',')
                if len(parts) >= 3:
                    v = int(parts[2])
                    if   current_layer == 1: w1.append(v)
                    elif current_layer == 2: w2.append(v)
                    elif current_layer == 3: w3.append(v)

    # w_layer shape = (in_size, out_size) → transposer en (out_size, in_size)
    def transpose_and_save(w, in_size, out_size, filename):
        assert len(w) == in_size * out_size, \
            f"{filename}: attendu {in_size*out_size} valeurs, reçu {len(w)}"
        with open(os.path.join(out_dir, filename), 'w') as f:
            for o in range(out_size):
                for i in range(in_size):
                    # w[i * out_size + o] = poids entrée i → sortie o
                    f.write(f"{to_hex16(w[i * out_size + o])}\n")

    transpose_and_save(w1, 784, 128, "weights_l1.hex")
    transpose_and_save(w2, 128,  64, "weights_l2.hex")
    transpose_and_save(w3,  64,  10, "weights_l3.hex")
    print(f"  weights : L1={len(w1)}, L2={len(w2)}, L3={len(w3)}")

    # ── 4. Biais (dtype=int32) ───────────────────────────────────────────────
    try:
        b1_f = os.path.join(in_dir, f"results_int{w_bits}/layer1_b.hex")
        if os.path.exists(b1_f):
            b1 = read_int_file(b1_f)
            b2 = read_int_file(os.path.join(in_dir, f"results_int{w_bits}/layer2_b.hex"))
            b3 = read_int_file(os.path.join(in_dir, f"results_int{w_bits}/layer3_b.hex"))
        else:
            b1_file = find_file(
                os.path.join(in_dir, f"qat_{w_bits}bit_layer1_biases.hex")
            )
            b1 = read_int_file(b1_file)
            b2 = read_int_file(find_file(os.path.join(in_dir, f"qat_{w_bits}bit_layer2_biases.hex")))
            b3 = read_int_file(find_file(os.path.join(in_dir, f"qat_{w_bits}bit_layer3_biases.hex")))
    except FileNotFoundError:
        combined_bias_file = find_file(
            os.path.join(in_dir, f"qat_{w_bits}bit_quantized_biases.hex")
        )
        b1, b2, b3 = read_quantized_biases_file(combined_bias_file)

    assert len(b1) == 128, f"biases_l1.hex: attendu 128 valeurs, reçu {len(b1)}"
    assert len(b2) == 64,  f"biases_l2.hex: attendu 64 valeurs, reçu {len(b2)}"
    assert len(b3) == 10,  f"biases_l3.hex: attendu 10 valeurs, reçu {len(b3)}"

    with open(os.path.join(out_dir, "biases_l1.hex"), 'w') as f:
        for v in b1:
            f.write(f"{to_hex32(v)}\n")
    with open(os.path.join(out_dir, "biases_l2.hex"), 'w') as f:
        for v in b2:
            f.write(f"{to_hex32(v)}\n")
    with open(os.path.join(out_dir, "biases_l3.hex"), 'w') as f:
        for v in b3:
            f.write(f"{to_hex32(v)}\n")
    print(f"  biases  : L1={len(b1)}, L2={len(b2)}, L3={len(b3)}")

    # ── 5. Sorties (logits de référence) + génération des labels par argmax ───
    out_f = os.path.join(in_dir, f"results_int{in_bits}/outputs.hex")
    if os.path.exists(out_f):
        outputs = read_int_file(out_f)
    else:
        output_file = find_file(
            os.path.join(in_dir, f"golden_outputs_{in_bits}bit.hex")
        )
        float_out = read_float32_file(output_file)
        outputs = [round(v) for v in float_out]

    n_classes = 10
    n_samples = len(outputs) // n_classes
    print(f"  outputs : {len(outputs)} valeurs ({n_samples} samples × {n_classes} classes)")

    with open(os.path.join(out_dir, "output_clean.hex"), 'w') as f:
        for v in outputs:
            f.write(f"{to_hex8(clip8(v))}\n")

    # Labels = argmax des logits de référence (classe prédite par le modèle Python)
    # C'est la référence correcte pour évaluer la fidélité du hardware.
    labels = []
    for s in range(n_samples):
        logits_s = outputs[s * n_classes:(s + 1) * n_classes]
        labels.append(logits_s.index(max(logits_s)))
    with open(os.path.join(out_dir, "labels_clean.hex"), 'w') as f:
        for v in labels:
            f.write(f"{v & 0xFF:02x}\n")
    print(f"  labels  : {n_samples} valeurs générées par argmax → labels_clean.hex")

    # ── 6. Caclul des MULT et SHIFT depuis les fichiers M_mult, M_shift  ─────────
    mults = [1, 1, 1]
    shifts = [16, 16, 16]
    for idx, layer_idx in enumerate([1, 2, 3]):
        mult_f = os.path.join(in_dir, f"results_int{w_bits}/layer{layer_idx}_M_mult.hex")
        shift_f = os.path.join(in_dir, f"results_int{w_bits}/layer{layer_idx}_M_shift.hex")
        if os.path.exists(mult_f):
            mults[idx] = read_int_file(mult_f)[0]
        if os.path.exists(shift_f):
            shifts[idx] = read_int_file(shift_f)[0]
    
    with open(os.path.join(out_dir, "config.sv"), 'w') as f:
        f.write(f"`define N_BITS {w_bits}\n")
        f.write(f"`define MULT_L1 {mults[0]}\n")
        f.write(f"`define SHIFT_L1 {shifts[0]}\n")
        f.write(f"`define MULT_L2 {mults[1]}\n")
        f.write(f"`define SHIFT_L2 {shifts[1]}\n")
        f.write(f"`define MULT_L3 {mults[2]}\n")
        f.write(f"`define SHIFT_L3 {shifts[2]}\n")

    # ── 7. Activations (dtype=float32, valeurs entières stockées en float) ──
    #   golden_act1 = sortie linéaire couche 1 AVANT relu, quantifiée int8
    #   golden_act2 = sortie linéaire couche 2 AVANT relu, quantifiée int8
    #   On applique relu (max(0, v)) pour obtenir la référence post-relu
    for act_idx in (1, 2):
        act_file = os.path.join(in_dir, f"golden_act{act_idx}_{in_bits}bit.hex")
        if not os.path.exists(act_file):
            print(f"  act{act_idx}    : fichier introuvable, ignoré")
            continue
        activations = read_float32_file(act_file)
        # Fichier "raw" (avant relu) → pour vérification
        with open(os.path.join(out_dir, f"act{act_idx}_prerelU_clean.hex"), 'w') as f:
            for v in activations:
                f.write(f"{to_hex8(clip8(round(v)))}\n")
        # Fichier post-relu → reference comparable à sim_act{idx}_out.hex
        with open(os.path.join(out_dir, f"act{act_idx}_clean.hex"), 'w') as f:
            for v in activations:
                relu_v = max(0, round(v))
                f.write(f"{to_hex8(clip8(relu_v))}\n")
        print(f"  act{act_idx}    : {len(activations)} valeurs  → act{act_idx}_clean.hex  +  act{act_idx}_prerelU_clean.hex")

    print("Done.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--in_dir',   required=True,       help='Dossier contenant les fichiers golden')
    parser.add_argument('--out_dir',  default='.',         help='Dossier de sortie')
    parser.add_argument('--in_bits',  type=int, required=True, help='Bits pour les entrées/activations')
    parser.add_argument('--w_bits',   type=int, required=True, help='Bits pour les poids')
    args = parser.parse_args()
    process_file(args.in_dir, args.in_bits, args.w_bits, args.out_dir)


