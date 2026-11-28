"""
Calculadora de Espaço de Estados (DCA-3701, 3ª Unidade).
Análise (estabilidade, controlabilidade, observabilidade), formas canônicas,
realimentação de estados e observador por Ackermann, seguidor de referência
contínuo e discreto, e discretização (G, H). Cada etapa mostra a fórmula e as contas.

Rodar localmente:  streamlit run app.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from espaco_estados import (ackermann_K, ackermann_L, analisar, discretizar_simbolico,
                            discretizar_ss, formas_canonicas, ler_matriz, ler_polinomio,
                            ler_polos, matriz_controlabilidade, seguidor_continuo,
                            seguidor_discreto, simular_continuo, simular_discreto)

st.set_page_config(page_title="Espaço de Estados", page_icon="🧮", layout="wide")


# ----------------------------------------------------------------------
# formatação (vírgula decimal, como no gabarito)
# ----------------------------------------------------------------------
def fmt(x, casas=4):
    x = float(np.real(x))
    if abs(x) < 1e-10:
        x = 0.0
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.{casas}f}".rstrip('0').rstrip('.').replace('.', ',')


def lx(x, casas=4):
    """Número em LaTeX com vírgula decimal."""
    return fmt(x, casas).replace(',', '{,}')


def lx_c(z, casas=4):
    z = complex(z)
    if abs(z.imag) < 1e-9:
        return lx(z.real, casas)
    sinal = '+' if z.imag >= 0 else '-'
    return f"{lx(z.real, casas)} {sinal} {lx(abs(z.imag), casas)}i"


def txt_c(z, casas=4):
    z = complex(z)
    if abs(z.imag) < 1e-9:
        return fmt(z.real, casas)
    sinal = '+' if z.imag >= 0 else '−'
    return f"{fmt(z.real, casas)} {sinal} {fmt(abs(z.imag), casas)}i"


def mat(M, casas=4):
    M = np.atleast_2d(M)
    linhas = [' & '.join(lx(v, casas) for v in linha) for linha in M]
    return r'\begin{bmatrix}' + r' \\ '.join(linhas) + r'\end{bmatrix}'


def poli(coefs, var='s'):
    """[1, 14, 45, 50] -> s^3 + 14s^2 + 45s + 50"""
    n = len(coefs) - 1
    termos = []
    for i, c in enumerate(coefs):
        c = float(np.real(c))
        if abs(c) < 1e-10:
            continue
        k = n - i
        cabs = lx(abs(c))
        corpo = (cabs if k == 0 else ('' if cabs == '1' else cabs) + (var if k == 1 else f'{var}^{{{k}}}'))
        termos.append(('-' if c < 0 else '+', corpo))
    if not termos:
        return '0'
    out = ('-' if termos[0][0] == '-' else '') + termos[0][1]
    for sg, corpo in termos[1:]:
        out += f' {sg} {corpo}'
    return out


def fator(p, var='s'):
    """(s - p) escrito com os sinais resolvidos."""
    p = complex(p)
    re_, im_ = -p.real, -p.imag
    t = var
    if abs(re_) > 1e-12:
        t += f" {'+' if re_ > 0 else '-'} {lx(abs(re_))}"
    if abs(im_) > 1e-12:
        t += f" {'+' if im_ > 0 else '-'} {lx(abs(im_))}i"
    return f"({t})"


def lista_polos(polos):
    return ',\\; '.join(lx_c(p) for p in polos)


st.sidebar.title("🧮 Espaço de Estados")
MOSTRAR = st.sidebar.toggle("Mostrar fórmulas e contas passo a passo", value=True)


def formula(*linhas):
    if MOSTRAR:
        for l in linhas:
            st.latex(l)


def nota(texto):
    if MOSTRAR:
        st.markdown(texto)


# ----------------------------------------------------------------------
# entradas
# ----------------------------------------------------------------------
def entrada_matrizes(chave, padrao, nomes=('A', 'B', 'C')):
    c1, c2, c3 = st.columns([2, 1, 1.4])
    tA = c1.text_area(f"Matriz {nomes[0]}", padrao[0], key=f"{chave}_A", height=100)
    tB = c2.text_area(f"Matriz {nomes[1]} (coluna)", padrao[1], key=f"{chave}_B", height=100)
    tC = c3.text_area(f"Matriz {nomes[2]} (linha)", padrao[2], key=f"{chave}_C", height=100)
    try:
        A, B, C = ler_matriz(tA), ler_matriz(tB), ler_matriz(tC)
    except Exception as e:
        st.error(f"Erro ao ler as matrizes: {e}")
        st.stop()
    n = A.shape[0]
    if A.shape != (n, n):
        st.error(f"{nomes[0]} precisa ser quadrada."); st.stop()
    if B.shape == (1, n) and n > 1:
        B = B.T
    if B.shape != (n, 1):
        st.error(f"{nomes[1]} precisa ter {n} elementos (uma coluna)."); st.stop()
    if C.shape == (n, 1) and n > 1:
        C = C.T
    if C.shape != (1, n):
        st.error(f"{nomes[2]} precisa ter {n} elementos (uma linha)."); st.stop()
    return A, B, C


def entrada_tf(chave, padrao, forma_padrao=0):
    c1, c2, c3 = st.columns([1, 1, 1])
    tn = c1.text_input("Numerador de G(s)", padrao[0], key=f"{chave}_num")
    td = c2.text_input("Denominador de G(s)", padrao[1], key=f"{chave}_den")
    forma = c3.radio("Realização", ["Forma canônica controlável", "Forma canônica observável"],
                     index=forma_padrao, key=f"{chave}_forma")
    try:
        num, den = ler_polinomio(tn), ler_polinomio(td)
        fc = formas_canonicas(num, den)
    except Exception as e:
        st.error(f"Erro: {e}")
        st.stop()
    st.latex(r"G(s) = \dfrac{" + poli(num.coeffs) + "}{" + poli(den.coeffs) + "}")
    mostrar_canonica(fc, forma)
    A, B, C = fc["controlavel"] if forma.endswith("controlável") else fc["observavel"]
    if abs(fc["D"]) > 1e-12:
        st.info(f"G(s) é própria (mesmo grau): há transmissão direta D = {fmt(fc['D'])}. "
                "Os projetos abaixo usam A, B e C.")
    return A, B, C


def mostrar_canonica(fc, forma):
    n, alfa, beta = fc["n"], fc["alfa"], fc["beta"]
    nota("Escreve-se o denominador mônico e o numerador no mesmo grau n:")
    formula(r"G(s) = \frac{b_0 s^n + b_1 s^{n-1} + \dots + b_n}{s^n + \alpha_1 s^{n-1} + \dots + \alpha_n}")
    al = ',\\; '.join(rf"\alpha_{i} = {lx(alfa[i])}" for i in range(1, n + 1))
    be = ',\\; '.join(rf"\beta_{i} = {lx(beta[i - 1])}" for i in range(1, n + 1))
    formula(al, be)
    if abs(fc["D"]) > 1e-12:
        formula(rf"D = b_0 = {lx(fc['D'])},\qquad \beta_i = b_i - \alpha_i b_0")
    A, B, C = fc["controlavel"] if forma.endswith("controlável") else fc["observavel"]
    st.latex(rf"\mathbf{{A}} = {mat(A)}\quad \mathbf{{B}} = {mat(B)}\quad \mathbf{{C}} = {mat(C)}")


def entrada_sistema(chave, padrao_mat, padrao_tf, modo_padrao=0, forma_padrao=0):
    modo = st.radio("Como o sistema é dado?", ["Matrizes A, B, C", "Função de transferência G(s)"],
                    index=modo_padrao, horizontal=True, key=f"{chave}_modo")
    if modo.startswith("Matrizes"):
        A, B, C = entrada_matrizes(chave, padrao_mat)
        st.latex(rf"\dot{{\mathbf{{x}}}} = {mat(A)}\mathbf{{x}} + {mat(B)}u \qquad y = {mat(C)}\mathbf{{x}}")
        return A, B, C
    return entrada_tf(chave, padrao_tf, forma_padrao)


def entrada_polos(rotulo, padrao, chave):
    t = st.text_input(rotulo, padrao, key=chave,
                      help="Separe por ';' (ou ', ' ou ' e '). Vírgula colada no número é decimal. "
                           "Use ± para o par conjugado: -2 ± 1i; -10")
    try:
        polos = ler_polos(t)
    except Exception as e:
        st.error(str(e)); st.stop()
    st.latex(r"\text{Polos desejados: }" + lista_polos(polos))
    return polos


# ----------------------------------------------------------------------
# blocos de exibição reutilizados
# ----------------------------------------------------------------------
def mostrar_delta(polos, coefs, var='s'):
    formula(rf"\Delta({var}) = " + ''.join(fator(p, var) for p in polos) + " = " + poli(coefs, var))


def mostrar_q(coefs, potencias, q, nomeA='A', nome_q='q_c'):
    n = len(coefs) - 1
    if MOSTRAR:
        for k in range(2, n + 1):
            st.latex(rf"\mathbf{{{nomeA}}}^{{{k}}} = {mat(potencias[k])}")
    termos = []
    for i, c in enumerate(coefs):
        k = n - i
        if abs(c) < 1e-12:
            continue
        base = r"\mathbf{I}" if k == 0 else (rf"\mathbf{{{nomeA}}}" if k == 1 else rf"\mathbf{{{nomeA}}}^{{{k}}}")
        cc = '' if abs(c - 1) < 1e-12 else lx(abs(c))
        termos.append(('-' if c < 0 else '+', cc + base))
    expr = ('-' if termos[0][0] == '-' else '') + termos[0][1] + ''.join(f" {s} {t}" for s, t in termos[1:])
    formula(rf"{nome_q}(\mathbf{{{nomeA}}}) = {expr} = {mat(q)}")


def bloco_ackermann_K(r, polos, nomeA='A', nomeB='B', nomeK='K', nomeU='U'):
    n = len(r["coefs"]) - 1
    nota(f"**Polinômio desejado** para ({nomeA} + {nomeB}{nomeK}):")
    mostrar_delta(polos, r["coefs"])
    nota("**Matriz q_c** (Cayley-Hamilton: troca-se s pela matriz):")
    mostrar_q(r["coefs"], r["potencias"], r["q"], nomeA, 'q_c')
    pot = ' & '.join([rf"\mathbf{{{nomeB}}}", rf"\mathbf{{{nomeA}{nomeB}}}"] +
                     [rf"\mathbf{{{nomeA}}}^{{{k}}}\mathbf{{{nomeB}}}" for k in range(2, n)])
    nota("**Matriz de controlabilidade** e sua inversa:")
    formula(rf"\mathbf{{{nomeU}}} = \begin{{bmatrix}} {pot} \end{{bmatrix}} = {mat(r['U'])}"
            rf"\qquad \det \mathbf{{{nomeU}}} = {lx(r['detU'])}",
            rf"\mathbf{{{nomeU}}}^{{-1}} = {mat(r['Uinv'])}")
    zeros = ' & '.join(['0'] * (n - 1) + ['1'])
    nota("**Fórmula de Ackermann:**")
    formula(rf"\mathbf{{{nomeK}}} = -\begin{{bmatrix}} {zeros} \end{{bmatrix}}\mathbf{{{nomeU}}}^{{-1}}q_c(\mathbf{{{nomeA}}})"
            rf" = {mat(r['linha'])}{mat(r['q'])}")
    st.latex(rf"\boxed{{\mathbf{{{nomeK}}} = {mat(r['K'])}}}")


def conferir_polos(polos_obtidos, rotulo):
    st.markdown(f"**Conferência — autovalores de {rotulo}:** " +
                ", ".join(txt_c(p) for p in sorted(polos_obtidos, key=lambda z: (z.real, z.imag))))


def grafico(t, y, discreto=False, rotulo_x="t (s)"):
    fig, ax = plt.subplots(figsize=(8, 3.3))
    if discreto:
        ax.step(t, y, where='post', lw=2, label="y(k)")
        ax.plot(t, y, 'o', ms=3)
    else:
        ax.plot(t, y, lw=2, label="y(t)")
    ax.axhline(1, color='gray', ls='--', lw=1, label="referência = 1")
    ax.set_xlabel(rotulo_x); ax.set_ylabel("saída"); ax.grid(alpha=0.3); ax.legend(loc="lower right")
    st.pyplot(fig)


# ======================================================================
# MENU
# ======================================================================
MODOS = [
    "1. Estabilidade, controlabilidade e observabilidade",
    "2. Forma canônica a partir de G(s)",
    "3. Realimentação de estados (K)",
    "4. Observador de estados (L)",
    "5. Seguidor de referência contínuo",
    "6. Discretizar o sistema (G, H)",
    "7. Seguidor de referência discreto",
]
modo = st.sidebar.radio("O que a questão pede?", MODOS)

with st.sidebar.expander("Como digitar"):
    st.markdown(
        "**Matrizes:** linhas separadas por `;` (ou Enter), elementos por espaço.  \n"
        "`-4 3 0; -1 -4 -1; 0 0 -2`  \n"
        "B em coluna: `0; 0; 3`  ·  C em linha: `1 0 0`\n\n"
        "**Polinômios:** `3s^2 + 4s - 2`, `s(s+3)`, `1 4 4 0`\n\n"
        "**Polos:** `-2 ± 1i; -10`  ·  `-1,0 ± 0,1i, -5 e -12`  ·  `±0,5 ± 0,5i`\n\n"
        "Vírgula decimal é aceita."
    )
st.sidebar.caption("Convenções do professor: u = Kx (malha A + BK), observador A − LC, "
                   "K = −[0 … 1]U⁻¹q_c(A), L = q_o(A)V⁻¹[0 … 1]ᵀ.")

EX1_S1 = ("-4 3 0; -1 -4 -1; 0 0 -2", "0; 0; 3", "1 0 0")
EX1_S2 = ("-5 1 0; 2 7 -1; 0 -3 6", "0; 0; 1", "1 -2 3")
TF_EX = ("3s^2 + 4s - 2", "s^3 + 3s^2 + 7s + 5")

# ======================================================================
# 1. ANÁLISE
# ======================================================================
if modo == MODOS[0]:
    st.title("Estabilidade, controlabilidade e observabilidade")
    tipo = st.radio("Tempo", ["Contínuo (ẋ = Ax + Bu)", "Discreto (x(k+1) = Gx(k) + Hu(k))"], horizontal=True)
    discreto = tipo.startswith("Discreto")
    A, B, C = entrada_sistema("an", EX1_S1, TF_EX)
    r = analisar(A, B, C, discreto)
    n = A.shape[0]
    var = 'z' if discreto else 's'

    st.header("a) Polinômio característico e estabilidade")
    if MOSTRAR:
        linhas = []
        for i in range(n):
            el = []
            for j in range(n):
                a = A[i, j]
                if i == j:
                    el.append(var if abs(a) < 1e-12 else f"{var} {'-' if a > 0 else '+'} {lx(abs(a))}")
                else:
                    el.append(lx(-a))
            linhas.append(' & '.join(el))
        st.latex(rf"\det({var}\mathbf{{I}} - \mathbf{{A}}) = \det\begin{{bmatrix}}" + r' \\ '.join(linhas) +
                 r"\end{bmatrix} = " + poli(r["coefs"], var))
    else:
        st.latex(rf"\det({var}\mathbf{{I}} - \mathbf{{A}}) = " + poli(r["coefs"], var))
    st.markdown("**Autovalores:** " + ", ".join(txt_c(l) for l in r["autovalores"]))
    if discreto:
        st.dataframe(pd.DataFrame([{"Autovalor": txt_c(l), "|z|": round(abs(l), 4)} for l in r["autovalores"]]),
                     hide_index=True)
        crit = "todos os autovalores estão dentro do círculo unitário (|z| < 1)"
        crit_n = "há autovalor com |z| ≥ 1"
    else:
        crit = "todos os autovalores têm parte real negativa"
        crit_n = "há autovalor com parte real ≥ 0"
    if r["estavel"]:
        st.success(f"Como {crit}, o sistema é **estável**.")
    else:
        st.error(f"Como {crit_n}, o sistema é **instável**.")

    st.header("b) Matriz de controlabilidade")
    nomes = [r"\mathbf{B}", r"\mathbf{AB}"] + [rf"\mathbf{{A}}^{{{k}}}\mathbf{{B}}" for k in range(2, n)]
    if MOSTRAR:
        for k in range(1, n):
            ant = r"\mathbf{B}" if k == 1 else (r"\mathbf{AB}" if k == 2 else rf"\mathbf{{A}}^{{{k - 1}}}\mathbf{{B}}")
            st.latex(rf"{nomes[k]} = \mathbf{{A}}\,{ant} = {mat(A)}{mat(r['colsU'][k - 1])} = {mat(r['colsU'][k])}")
    st.latex(rf"\mathbf{{U}} = \begin{{bmatrix}} {' & '.join(nomes)} \end{{bmatrix}} = {mat(r['U'])}"
             rf"\qquad \det\mathbf{{U}} = {lx(np.linalg.det(r['U']))}")
    (st.success if r["controlavel"] else st.error)(
        f"Como RANK(U) = {r['posto_U']}{' = n' if r['controlavel'] else f' < {n}'}, o sistema "
        f"{'é' if r['controlavel'] else 'NÃO é'} **controlável**.")

    st.header("c) Matriz de observabilidade")
    nomesV = [r"\mathbf{C}", r"\mathbf{CA}"] + [rf"\mathbf{{CA}}^{{{k}}}" for k in range(2, n)]
    if MOSTRAR:
        for k in range(1, n):
            st.latex(rf"{nomesV[k]} = {mat(r['linV'][k - 1])}{mat(A)} = {mat(r['linV'][k])}")
    st.latex(rf"\mathbf{{V}} = \begin{{bmatrix}} {r' \\ '.join(nomesV)} \end{{bmatrix}} = {mat(r['V'])}"
             rf"\qquad \det\mathbf{{V}} = {lx(np.linalg.det(r['V']))}")
    (st.success if r["observavel"] else st.error)(
        f"Como RANK(V) = {r['posto_V']}{' = n' if r['observavel'] else f' < {n}'}, o sistema "
        f"{'é' if r['observavel'] else 'NÃO é'} **observável**.")

# ======================================================================
# 2. FORMA CANÔNICA
# ======================================================================
elif modo == MODOS[1]:
    st.title("Forma canônica a partir de G(s)")
    c1, c2 = st.columns(2)
    tn = c1.text_input("Numerador de G(s)", TF_EX[0])
    td = c2.text_input("Denominador de G(s)", TF_EX[1])
    try:
        num, den = ler_polinomio(tn), ler_polinomio(td)
        fc = formas_canonicas(num, den)
    except Exception as e:
        st.error(f"Erro: {e}"); st.stop()
    st.latex(r"G(s) = \dfrac{" + poli(num.coeffs) + "}{" + poli(den.coeffs) + "}")
    st.header("Forma canônica controlável")
    formula(r"\mathbf{A} = \begin{bmatrix} 0 & 1 & \cdots & 0 \\ \vdots & & \ddots & \\ 0 & 0 & \cdots & 1 \\ "
            r"-\alpha_n & -\alpha_{n-1} & \cdots & -\alpha_1 \end{bmatrix}\quad "
            r"\mathbf{B} = \begin{bmatrix} 0 \\ \vdots \\ 0 \\ 1 \end{bmatrix}\quad "
            r"\mathbf{C} = \begin{bmatrix} \beta_n & \beta_{n-1} & \cdots & \beta_1 \end{bmatrix}")
    mostrar_canonica(fc, "controlável")
    st.header("Forma canônica observável")
    formula(r"\mathbf{A} = \begin{bmatrix} 0 & \cdots & 0 & -\alpha_n \\ 1 & \cdots & 0 & -\alpha_{n-1} \\ "
            r"\vdots & \ddots & & \vdots \\ 0 & \cdots & 1 & -\alpha_1 \end{bmatrix}\quad "
            r"\mathbf{B} = \begin{bmatrix} \beta_n \\ \beta_{n-1} \\ \vdots \\ \beta_1 \end{bmatrix}\quad "
            r"\mathbf{C} = \begin{bmatrix} 0 & \cdots & 0 & 1 \end{bmatrix}")
    A, B, C = fc["observavel"]
    st.latex(rf"\mathbf{{A}} = {mat(A)}\quad \mathbf{{B}} = {mat(B)}\quad \mathbf{{C}} = {mat(C)}")
    if abs(fc["D"]) > 1e-12:
        st.latex(rf"D = {lx(fc['D'])}")

# ======================================================================
# 3. REALIMENTAÇÃO DE ESTADOS
# ======================================================================
elif modo == MODOS[2]:
    st.title("Realimentação de estados  u(t) = K x(t)")
    A, B, C = entrada_sistema("K", EX1_S1, TF_EX)
    n = A.shape[0]
    polos = entrada_polos(f"Polos desejados para A + BK ({n} polos)", "-2 ± 1i; -10", "K_polos")
    try:
        r = ackermann_K(A, B, polos)
    except Exception as e:
        st.error(str(e)); st.stop()
    bloco_ackermann_K(r, polos)
    conferir_polos(r["polos_mf"], "A + BK")
    formula(rf"\mathbf{{A}} + \mathbf{{BK}} = {mat(r['Acl'])}")

# ======================================================================
# 4. OBSERVADOR
# ======================================================================
elif modo == MODOS[3]:
    st.title("Observador de estados  (A − LC)")
    A, B, C = entrada_sistema("L", EX1_S2, TF_EX)
    n = A.shape[0]
    polos = entrada_polos(f"Polos desejados para o observador ({n} polos)", "-1 ± 1i; -10", "L_polos")
    try:
        r = ackermann_L(A, C, polos)
    except Exception as e:
        st.error(str(e)); st.stop()
    nota("**Polinômio desejado** para (A − LC):")
    mostrar_delta(polos, r["coefs"])
    nota("**Matriz q_o:**")
    mostrar_q(r["coefs"], r["potencias"], r["q"], 'A', 'q_o')
    nomesV = [r"\mathbf{C}", r"\mathbf{CA}"] + [rf"\mathbf{{CA}}^{{{k}}}" for k in range(2, n)]
    nota("**Matriz de observabilidade** e sua inversa:")
    formula(rf"\mathbf{{V}} = \begin{{bmatrix}} {r' \\ '.join(nomesV)} \end{{bmatrix}} = {mat(r['V'])}"
            rf"\qquad \det\mathbf{{V}} = {lx(r['detV'])}",
            rf"\mathbf{{V}}^{{-1}} = {mat(r['Vinv'])}")
    zeros = r' \\ '.join(['0'] * (n - 1) + ['1'])
    nota("**Fórmula de Ackermann:**")
    formula(rf"\mathbf{{L}} = q_o(\mathbf{{A}})\mathbf{{V}}^{{-1}}\begin{{bmatrix}} {zeros} \end{{bmatrix}}"
            rf" = {mat(r['q'])}{mat(r['coluna'])}")
    st.latex(rf"\boxed{{\mathbf{{L}} = {mat(r['L'])}}}")
    conferir_polos(r["polos_mf"], "A − LC")
    formula(rf"\mathbf{{A}} - \mathbf{{LC}} = {mat(r['Acl'])}")
    nota("Equação do observador:")
    formula(r"\dot{\hat{\mathbf{x}}} = (\mathbf{A} - \mathbf{LC})\hat{\mathbf{x}} + \mathbf{B}u + \mathbf{L}y")

# ======================================================================
# 5. SEGUIDOR CONTÍNUO
# ======================================================================
elif modo == MODOS[4]:
    st.title("Seguidor de referência contínuo (entrada degrau)")
    A, B, C = entrada_sistema("sc", ("-6 1 0; -11 0 1; -6 0 0", "2; 6; 2", "1 0 0"), TF_EX)
    n = A.shape[0]
    polos = entrada_polos(f"Polos do seguidor ({n + 1} com integrador, ou {n} sem integrador)",
                          "-1,0 ± 0,1i; -5; -12", "sc_polos")
    try:
        r = seguidor_continuo(A, B, C, polos)
    except Exception as e:
        st.error(str(e)); st.stop()

    if r["integrador"]:
        nota("Acrescenta-se um integrador do erro, ξ' = r − y, e realimenta-se o estado aumentado:")
        formula(r"\dot{\xi} = r - y = r - \mathbf{C}\mathbf{x} \qquad u = \mathbf{K}\mathbf{x} + k_i\,\xi",
                r"\begin{bmatrix}\dot{\mathbf{x}} \\ \dot{\xi}\end{bmatrix} = "
                r"\underbrace{\begin{bmatrix}\mathbf{A} & \mathbf{0} \\ -\mathbf{C} & 0\end{bmatrix}}_{\hat{\mathbf{A}}}"
                r"\begin{bmatrix}\mathbf{x} \\ \xi\end{bmatrix} + "
                r"\underbrace{\begin{bmatrix}\mathbf{B} \\ 0\end{bmatrix}}_{\hat{\mathbf{B}}}u + "
                r"\begin{bmatrix}\mathbf{0} \\ 1\end{bmatrix}r")
        st.latex(rf"\hat{{\mathbf{{A}}}} = {mat(r['Ah'])}\qquad \hat{{\mathbf{{B}}}} = {mat(r['Bh'])}")
        nota("O ganho aumentado K̂ = [K  kᵢ] sai de Ackermann aplicado a (Â, B̂):")
        bloco_ackermann_K(r["ack"], polos, nomeA=r'\hat{A}', nomeB=r'\hat{B}', nomeK=r'\hat{K}', nomeU=r'\hat{U}')
        st.latex(rf"\boxed{{\mathbf{{K}} = {mat(r['K'])}\qquad k_i = {lx(r['ki'])}}}")
        st.latex(rf"u(t) = {mat(r['K'])}\mathbf{{x}}(t) + ({lx(r['ki'])})\int_0^t \big(r - y\big)\,d\tau")
        conferir_polos(np.linalg.eigvals(r["Acl"]), "Â + B̂K̂")
    else:
        nota("Com n polos não se acrescenta integrador (serve para planta tipo 1, que já tem polo na origem). "
             "Projeta-se K por Ackermann e um ganho de referência N para erro nulo ao degrau:")
        formula(r"u = \mathbf{K}\mathbf{x} + N\,r \qquad N = -\frac{1}{\mathbf{C}(\mathbf{A}+\mathbf{BK})^{-1}\mathbf{B}}")
        bloco_ackermann_K(r["ack"], polos)
        formula(rf"\mathbf{{C}}(\mathbf{{A}}+\mathbf{{BK}})^{{-1}}\mathbf{{B}} = {lx(r['dc'])}"
                rf"\;\;\Rightarrow\;\; N = {lx(r['N'])}")
        st.latex(rf"\boxed{{u(t) = {mat(r['K'])}\mathbf{{x}}(t) + {lx(r['N'])}\,r(t)}}")
        conferir_polos(np.linalg.eigvals(r["Acl"]), "A + BK")
        if abs(analisar(A, B, C)["coefs"][-1]) > 1e-9:
            st.warning("A planta não tem polo na origem: sem integrador, o seguidor fica sensível a "
                       "erro de modelo. Com n+1 polos o app usa o integrador.")

    st.subheader("Resposta ao degrau unitário")
    sim = simular_continuo(r["Acl"], r["Bcl"], r["Ccl"])
    if sim is None:
        st.error("Malha fechada instável.")
    else:
        t, y = sim
        st.metric("y(∞)", fmt(y[-1]))
        grafico(t, y)

# ======================================================================
# 6. DISCRETIZAÇÃO
# ======================================================================
elif modo == MODOS[5]:
    st.title("Discretização do sistema: matrizes G e H")
    A, B, C = entrada_sistema("dz", ("0 1; 0 -1", "0; 1", "-2 3"), ("3s - 2", "s^2 + s"), modo_padrao=1)
    T = st.number_input("Período de amostragem T (s)", min_value=1e-6, value=1.0, step=0.1, format="%.4f")
    formula(r"\mathbf{G}(T) = e^{\mathbf{A}T},\qquad e^{\mathbf{A}t} = \mathcal{L}^{-1}\left\{(s\mathbf{I}-\mathbf{A})^{-1}\right\}",
            r"\mathbf{H}(T) = \left(\int_0^T e^{\mathbf{A}t}\,dt\right)\mathbf{B}")
    if st.checkbox("Mostrar e^{At} simbólico (sympy; pode levar alguns segundos)", value=A.shape[0] <= 2):
        @st.cache_data(show_spinner="Calculando e^{At}…")
        def _simb(Ab, Bb, Tb):
            r = discretizar_simbolico(np.array(Ab), np.array(Bb), Tb)
            if r is None:
                return None
            lt = r["latex"]
            return {k: lt(r[k]) for k in ("sIA", "inv", "eAt", "int", "G_exato", "H_exato")}
        simb = _simb(A.tolist(), B.tolist(), T)
        if simb is None:
            st.info("Para esta matriz o passo simbólico fica pesado; abaixo vai o resultado numérico exato.")
        else:
            st.latex(r"s\mathbf{I} - \mathbf{A} = " + simb["sIA"])
            st.latex(r"(s\mathbf{I} - \mathbf{A})^{-1} = " + simb["inv"])
            st.latex(r"e^{\mathbf{A}t} = " + simb["eAt"])
            st.latex(r"\int_0^t e^{\mathbf{A}\tau}d\tau = " + simb["int"])
            st.latex(rf"\mathbf{{G}}({lx(T)}) = " + simb["G_exato"] + r"\qquad \mathbf{H}(" + lx(T) + ") = " + simb["H_exato"])
    G, H = discretizar_ss(A, B, T)
    st.latex(rf"\boxed{{\mathbf{{G}} = {mat(G)}\qquad \mathbf{{H}} = {mat(H)}}}")
    st.latex(rf"\mathbf{{x}}(k+1) = {mat(G)}\mathbf{{x}}(k) + {mat(H)}u(k)\qquad y(k) = {mat(C)}\mathbf{{x}}(k)")
    nota("Conferência: cada autovalor de A vai para z = e^{sT}:")
    if MOSTRAR:
        st.dataframe(pd.DataFrame([{"Autovalor de A": txt_c(p), "e^{sT}": txt_c(np.exp(p * T)),
                                    "Autovalor de G": txt_c(q)} for p, q in
                                   zip(sorted(np.linalg.eigvals(A), key=lambda z: z.real),
                                       sorted(np.linalg.eigvals(G), key=lambda z: np.log(abs(z) + 1e-300)))]),
                     hide_index=True)

# ======================================================================
# 7. SEGUIDOR DISCRETO
# ======================================================================
else:
    st.title("Seguidor de referência discreto (entrada degrau)")
    origem = st.radio("A planta é dada como", ["Contínua (discretizar com T)", "Discreta: matrizes G, H, C"],
                      horizontal=True)
    if origem.startswith("Contínua"):
        A, B, C = entrada_sistema("sd", ("0 1; 0 -1", "0; 1", "-2 3"), ("3s - 2", "s^2 + s"), modo_padrao=1)
        T = st.number_input("Período de amostragem T (s)", min_value=1e-6, value=1.0, step=0.1, format="%.4f")
        G, H = discretizar_ss(A, B, T)
        nota("Discretizando (G = e^{AT}, H = ∫₀ᵀ e^{At}dt B; detalhes no item 6 do menu):")
        st.latex(rf"\mathbf{{G}} = {mat(G)}\qquad \mathbf{{H}} = {mat(H)}\qquad \mathbf{{C}} = {mat(C)}")
    else:
        G, H, C = entrada_matrizes("sdm", ("1 0 2; 0 1 0; 2 3 -1", "-1; 2; 0", "1 0 1"), nomes=('G', 'H', 'C'))
        st.latex(rf"\mathbf{{x}}(k+1) = {mat(G)}\mathbf{{x}}(k) + {mat(H)}u(k)\qquad y(k) = {mat(C)}\mathbf{{x}}(k)")
    n = G.shape[0]
    padrao = "0,5 ± 0,2i; -0,1" if origem.startswith("Contínua") else "±0,5 ± 0,5i"
    polos = entrada_polos(f"Polos do seguidor ({n + 1} polos)", padrao, f"sd_polos_{origem[:4]}")

    U, _ = matriz_controlabilidade(G, H)
    nota("Antes de tudo, verifica-se se (G, H) é controlável:")
    formula(rf"\mathbf{{W}} = \begin{{bmatrix}}\mathbf{{H}} & \mathbf{{GH}} & \cdots\end{{bmatrix}} = {mat(U)}"
            rf"\qquad \det = {lx(np.linalg.det(U))}")
    try:
        r = seguidor_discreto(G, H, C, polos)
    except Exception as e:
        st.error(str(e)); st.stop()

    nota("Integra-se o erro e escreve-se o sistema do erro (Ogata):")
    formula(r"v(k) = v(k-1) + r(k) - y(k)\qquad u(k) = -\mathbf{k}_2\,\mathbf{x}(k) + k_1\,v(k)",
            r"\begin{bmatrix}\mathbf{x}_e(k+1) \\ u_e(k+1)\end{bmatrix} = "
            r"\underbrace{\begin{bmatrix}\mathbf{G} & \mathbf{H} \\ \mathbf{0} & 0\end{bmatrix}}_{\hat{\mathbf{G}}}"
            r"\begin{bmatrix}\mathbf{x}_e(k) \\ u_e(k)\end{bmatrix} + "
            r"\underbrace{\begin{bmatrix}\mathbf{0} \\ 1\end{bmatrix}}_{\hat{\mathbf{H}}} w(k)")
    st.latex(rf"\hat{{\mathbf{{G}}}} = {mat(r['Gh'])}\qquad \hat{{\mathbf{{H}}}} = {mat(r['Hh'])}")
    nota("K̂ por Ackermann em (Ĝ, Ĥ), com a fórmula da folha (malha Ĝ + ĤK̂):")
    ack = r["ack"]
    mostrar_delta(polos, ack["coefs"], 'z')
    mostrar_q(ack["coefs"], ack["potencias"], ack["q"], r'\hat{G}', 'q_c')
    m = n + 1
    pot = ' & '.join([r"\hat{\mathbf{H}}", r"\hat{\mathbf{G}}\hat{\mathbf{H}}"] +
                     [rf"\hat{{\mathbf{{G}}}}^{{{k}}}\hat{{\mathbf{{H}}}}" for k in range(2, m)])
    formula(rf"\mathbf{{W}}_c = \begin{{bmatrix}} {pot} \end{{bmatrix}} = {mat(ack['U'])}"
            rf"\qquad \mathbf{{W}}_c^{{-1}} = {mat(ack['Uinv'])}")
    zeros = ' & '.join(['0'] * (m - 1) + ['1'])
    formula(rf"\hat{{\mathbf{{K}}}} = -\begin{{bmatrix}} {zeros} \end{{bmatrix}}\mathbf{{W}}_c^{{-1}}q_c(\hat{{\mathbf{{G}}}})"
            rf" = {mat(r['Kh'])}")
    nota("A fórmula de [k₂ k₁] da folha é a de Ogata, em que w(k) = −K̂ξ(k) (malha Ĝ − ĤK̂). "
         "Por isso entra nela o K̂ com o sinal trocado, **K̂_Og = −K̂**:")
    formula(rf"\hat{{\mathbf{{K}}}}_{{Og}} = {mat(r['Kh_og'])}",
            r"\begin{bmatrix}\mathbf{k}_2 & k_1\end{bmatrix} = \left(\hat{\mathbf{K}}_{Og} + "
            r"\begin{bmatrix}\mathbf{0} & 1\end{bmatrix}\right)"
            r"\begin{bmatrix}\mathbf{G}-\mathbf{I} & \mathbf{H} \\ \mathbf{CG} & \mathbf{CH}\end{bmatrix}^{-1}",
            rf"\begin{{bmatrix}}\mathbf{{G}}-\mathbf{{I}} & \mathbf{{H}} \\ \mathbf{{CG}} & \mathbf{{CH}}\end{{bmatrix}} = {mat(r['M'])}"
            rf"\qquad (\cdot)^{{-1}} = {mat(r['Minv'])}")
    st.latex(rf"\boxed{{\mathbf{{k}}_2 = {mat(r['k2'])}\qquad k_1 = {lx(r['k1'])}}}")
    st.latex(rf"u(k) = -{mat(r['k2'])}\mathbf{{x}}(k) + ({lx(r['k1'])})\,v(k),\qquad v(k) = v(k-1) + r(k) - y(k)")
    conferir_polos(r["polos_mf"], "[x(k); v(k)] em malha fechada")

    st.subheader("Resposta ao degrau unitário")
    sim = simular_discreto(r["Acl"], r["Bcl"], r["Ccl"])
    if sim is None:
        st.error("Malha fechada instável.")
    else:
        k, y = sim
        st.metric("y(∞)", fmt(y[-1]))
        grafico(k, y, discreto=True, rotulo_x="k (amostras)")
