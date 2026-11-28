# Calculadora de Espaço de Estados (Streamlit)

Resolve, com passo a passo, as questões da 3ª Unidade de DCA-3701 (Projeto de Sistemas de Controle):

1. Polinômio característico, estabilidade, matrizes de controlabilidade (U) e observabilidade (V)
2. Formas canônicas controlável e observável a partir de G(s)
3. Realimentação de estados u = Kx por Ackermann (malha A + BK)
4. Observador de estados por Ackermann (malha A − LC)
5. Seguidor de referência contínuo (com integrador, n+1 polos; ou sem, n polos)
6. Discretização do sistema: G = e^{AT}, H = ∫₀ᵀ e^{At}dt B (com e^{At} simbólico)
7. Seguidor de referência discreto (Ogata), com planta contínua ou já discreta

## Arquivos

- `app.py`: a interface (o que aparece no navegador)
- `espaco_estados.py`: os cálculos
- `requirements.txt`: as bibliotecas que o site precisa instalar

## Rodar localmente

    pip install -r requirements.txt
    streamlit run app.py
