.PHONY: all
.DEFAULT_GOAL := all

PYTHON ?= python
ENV_DIR ?= .venv
ENV_PYTHON ?= $(ENV_DIR)/bin/python

all: install run

env:
	@echo "Criando ambiente virtual em '$(ENV_DIR)'..."
	test -d $(ENV_DIR) \
		&& echo "Ambiente existente encontrado." \
	|| \
		$(PYTHON) -m venv $(ENV_DIR) \
		&& $(ENV_PYTHON) -m pip install --upgrade pip setuptools wheel \
		&& echo "Novo ambiente criado."

freeze: env
	@echo "Congelando dependências em requirements.txt..."
	$(ENV_PYTHON) -m pip freeze > requirements.txt
	@echo "Dependências congeladas."

install: env
	@echo "Instalando dependências de requirements.txt..."
	test -f requirements.txt \
		&& $(ENV_PYTHON) -m pip install -r requirements.txt \
		&& echo "Dependências instaladas." \
	|| echo "Arquivo requirements.txt não encontrado"

run:
	@echo "Iniciando dashboard..."
	$(ENV_PYTHON) ./dashboard/app.py

pdf:
	@echo "Gerando PDF a partir do notebook..."
	quarto check jupyter && quarto render ./notebooks/relatorio.ipynb --to pdf -o relatorio.pdf && echo "PDF gerado com sucesso: relatorio.pdf" \
		|| echo "Falha ao gerar o PDF. Verifique se Quarto com suporte ao Jupyter está instalado corretamente."

clean:
	@echo "Limpando arquivos gerados..."
	rm -rf relatorio.pdf relatorio_files/
	@echo "Limpeza concluída."