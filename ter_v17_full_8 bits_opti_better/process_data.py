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
        os.path.join(in_dir, f"golden_inputs_{in_bits}bit.hex"),
        os.path.join(in_dir, f"inputs/golden_inputs_{in_bits}bit.hex"),
    )
    inputs = read_int_file(input_file)
    with open(os.path.join(out_dir, "inputs_clean.hex"), 'w') as f:
        for v in inputs:
            f.write(f"{to_hex8(v)}\n")
    print(f"  inputs  : {len(inputs)} valeurs  → inputs_clean.hex")

    # ── 2. Labels (dtype=int32, valeur directe) ─────────────────────────────
    label_file = find_file(
        os.path.join(in_dir, f"golden_labels_{in_bits}bit.hex"),
        os.path.join(in_dir, f"labels/golden_labels_{in_bits}bit.hex"),
    )
    labels = read_int_file(label_file)   # les labels sont de petits entiers positifs
    with open(os.path.join(out_dir, "labels_clean.hex"), 'w') as f:
        for v in labels:
            f.write(f"{v & 0xFF:02x}\n")
    print(f"  labels  : {len(labels)} valeurs  → labels_clean.hex")

    # ── 3. Poids (dtype=int8, déjà quantifiés) ──────────────────────────────
    #   Ordre dans le fichier : shape=(in, out) stocké en row-major
    #   Le testbench charge flat_wN[out*in_size + in_idx]
    #   → transposer : pour chaque neurone de sortie r, écrire les in_size poids en entrée
    weight_file = find_file(
        os.path.join(in_dir, f"qat_{w_bits}bit_quantized_weights.hex"),
        os.path.join(in_dir, f"weights/qat_{w_bits}bit_quantized_weights.hex"),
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

    # w_layer shape = (in_size, out_size) → transposer en (out_size, out_in_size)
    # out_in_size permet d'ajouter un padding en colonnes (ex: 126 -> 128).
    def transpose_and_save(w, in_size, out_size, filename, out_in_size=None):
        if out_in_size is None:
            out_in_size = in_size
        assert out_in_size >= in_size, \
            f"{filename}: out_in_size ({out_in_size}) doit être >= in_size ({in_size})"
        assert len(w) == in_size * out_size, \
            f"{filename}: attendu {in_size*out_size} valeurs, reçu {len(w)}"
        with open(os.path.join(out_dir, filename), 'w') as f:
            for o in range(out_size):
                for i in range(out_in_size):
                    # w[i * out_size + o] = poids entrée i → sortie o
                    if i < in_size:
                        f.write(f"{to_hex8(w[i * out_size + o])}\n")
                    else:
                        f.write("00\n")

    transpose_and_save(w1, 784, 126, "weights_l1.hex")
    transpose_and_save(w2, 126,  64, "weights_l2.hex", out_in_size=128)
    transpose_and_save(w3,  64,  10, "weights_l3.hex")
    print(f"  weights : L1={len(w1)}, L2={len(w2)}, L3={len(w3)}")

    # ── 4. Biais (dtype=int32) ───────────────────────────────────────────────
    #   On accepte 2 formats d'export:
    #   - 3 fichiers séparés qat_*bit_layer{1,2,3}_biases.hex
    #   - 1 fichier combiné qat_*bit_quantized_biases.hex
    try:
        b1_file = find_file(
            os.path.join(in_dir, f"qat_{w_bits}bit_layer1_biases.hex"),
            os.path.join(in_dir, f"biases/qat_{w_bits}bit_layer1_biases.hex"),
        )
        b2_file = find_file(
            os.path.join(in_dir, f"qat_{w_bits}bit_layer2_biases.hex"),
            os.path.join(in_dir, f"biases/qat_{w_bits}bit_layer2_biases.hex"),
        )
        b3_file = find_file(
            os.path.join(in_dir, f"qat_{w_bits}bit_layer3_biases.hex"),
            os.path.join(in_dir, f"biases/qat_{w_bits}bit_layer3_biases.hex"),
        )
        b1 = read_int_file(b1_file)
        b2 = read_int_file(b2_file)
        b3 = read_int_file(b3_file)
    except FileNotFoundError:
        combined_bias_file = find_file(
            os.path.join(in_dir, f"qat_{w_bits}bit_quantized_biases.hex"),
            os.path.join(in_dir, f"biases/qat_{w_bits}bit_quantized_biases.hex"),
        )
        b1, b2, b3 = read_quantized_biases_file(combined_bias_file)

    assert len(b1) == 126, f"biases_l1.hex: attendu 126 valeurs, reçu {len(b1)}"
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

    # ── 5. Sorties (dtype=float32, logits flottants → arrondi int8) ─────────
    output_file = find_file(
        os.path.join(in_dir, f"golden_outputs_{in_bits}bit.hex"),
        os.path.join(in_dir, f"outputs/golden_outputs_{in_bits}bit.hex"),
    )
    outputs = read_float32_file(output_file)
    with open(os.path.join(out_dir, "output_clean.hex"), 'w') as f:
        for v in outputs:
            f.write(f"{to_hex8(clip8(round(v)))}\n")
    print(f"  outputs : {len(outputs)} valeurs  → output_clean.hex")

    # ── 6. Activations (dtype=float32, valeurs entières stockées en float) ──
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


