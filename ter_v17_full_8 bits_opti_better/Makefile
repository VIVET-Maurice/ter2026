# Nom du module de test
TARGET = tb_couche_lin_s_full_test
LIB = RTL_LIB

# Liste des fichiers sources
SOURCES = \
	couche_lin_s_full_poids_integre.sv \
	tb_couche_lin_s_full_test_n_entree.sv

# Commandes de base
all : init compile run

# Initialisation de la bibliothèque
init :
	@echo '********** INIT **********'
	@if [ -d $(LIB) ]; then rm -rf $(LIB); fi
	vlib $(LIB)
	vmap work $(LIB)

# Compilation
compile :
	@echo '********** COMPILATION **********'
	vlog -work $(LIB) -sv $(SOURCES)

# Exécution en mode console
run:
	@echo '********** RUN CONSOLE **********'
	vsim -c -voptargs="+acc" -lib $(LIB) -do "run -all; quit" $(TARGET)

# Nettoyage
clean :
	@echo '********** CLEAN **********'
	rm -rf $(LIB) transcript *.wlf modelsim.ini *.vstf *.log *.txt inference_report.txt
