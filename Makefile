# Reproduction capsule: The relation of ENSO with global surface temperature.
#
#   make all         figures/ and values/ from the data in data/
#   make manuscript  compile manuscript/manuscript.pdf
#   make notebooks   executed notebooks with inline figures -> notebooks/
#   make verify      rebuild into .verify/ and compare with the committed outputs
#   make clean       remove build intermediates (keeps committed outputs)
#
# The scripts are independent, so `make -j4 all` and `make -j4 verify` are faster.
#
# Run inside the environment defined in environment.yml, or set PYTHON=...

PYTHON ?= python

SCRIPTS := fig_map_of_boxes fig_lagcorr_lines fig_lagcorr_maps fig_composites fig_asymmetry text_values
SHARED  := scripts/config.py scripts/lib.py
DATA    := $(wildcard data/*.nc) $(wildcard data/shapefiles/natural_earth/*/*.shp)

.PHONY: all manuscript notebooks verify verify-clean clean help $(SCRIPTS:%=verify-%)

all: $(SCRIPTS:%=.build/%.stamp)

help:
	@sed -n '2,/^$$/s/^# *//p' Makefile

# One stamp per script, because a script writes several outputs.
.build/%.stamp: scripts/%.py $(SHARED) $(DATA)
	$(PYTHON) $<
	@mkdir -p .build && touch $@

manuscript: all
	cd manuscript && latexmk -pdf -interaction=nonstopmode manuscript.tex

notebooks: $(SCRIPTS:%=notebooks/%.ipynb)

notebooks/%.ipynb: scripts/%.py $(SHARED) $(DATA) scripts/build_notebooks.py
	@mkdir -p notebooks
	$(PYTHON) scripts/build_notebooks.py $< $@

verify: $(SCRIPTS:%=verify-%)
	$(PYTHON) scripts/verify.py .verify

verify-clean:
	@rm -rf .verify

$(SCRIPTS:%=verify-%): verify-%: verify-clean
	CAPSULE_FIGURES_DIR=$(abspath .verify/figures) CAPSULE_VALUES_DIR=$(abspath .verify/values) \
	  $(PYTHON) scripts/$*.py

clean:
	rm -rf .build .verify
	-cd manuscript && latexmk -C manuscript.tex >/dev/null 2>&1
