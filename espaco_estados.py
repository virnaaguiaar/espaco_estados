"""
Núcleo de cálculo: espaço de estados (3ª Unidade de DCA-3701).

Convenções do professor:
  realimentação de estados  u = K x            -> malha fechada A + B K
                            K = -[0 ... 0 1] U^-1 q_c(A)
  observador                malha fechada A - L C
                            L = q_o(A) V^-1 [0 ... 0 1]^T
  forma canônica controlável  A = companheira (última linha -α_n ... -α_1),
                              B = [0 ... 0 1]^T,  C = [β_n ... β_1]
  forma canônica observável   A = transposta da anterior, B = [β_n ... β_1]^T,
                              C = [0 ... 0 1]
Todos os sistemas são SISO (uma entrada, uma saída).
"""
import re

import numpy as np
from scipy import linalg, signal


# ======================================================================
# LEITURA DE TEXTO
# ======================================================================
def ler_polinomio(texto):
    """
    Converte texto em polinômio de s.
    Aceita: '5*(s+3)', '5(s+3)', 's(s+4)', 's^3 + 4s^2 + 4s', '0,2' ou coeficientes '1 4 4 0'.
    """
    t = texto.strip().replace(',', '.')
    if not t:
        raise ValueError("Campo vazio.")
    if re.fullmatch(r'[-+\d.\s;eE]+', t) and len(re.split(r'[\s;]+', t.strip())) > 1:
        return np.poly1d([float(c) for c in re.split(r'[\s;]+', t.strip()) if c])

    expr = t.replace('^', '**')
    expr = re.sub(r'(?<=[\d.)s])\s*\(', '*(', expr)
    expr = re.sub(r'(?<=[\d.)])\s*s', '*s', expr)
    if re.search(r'[^0-9s+\-*/().\s eE]', expr):
        raise ValueError(f"Caractere inválido em '{texto}'. Use apenas números, s, + - * ^ ( ).")
    s = np.poly1d([1.0, 0.0])
    resultado = eval(expr, {"__builtins__": {}}, {"s": s})
    if not isinstance(resultado, np.poly1d):
        resultado = np.poly1d([float(resultado)])
    return np.poly1d(resultado.coeffs.astype(float))


def ler_matriz(texto):
    """
    Linhas separadas por ';' ou quebra de linha; elementos por espaço.
    Vírgula é decimal. Ex.: '-4 3 0; -1 -4 -1; 0 0 -2'  ou  '0; 0; 3' (coluna).
    """
    t = texto.strip().replace('[', '').replace(']', '')
    if not t:
        raise ValueError("Matriz vazia.")
    t = t.replace(',', '.')
    linhas = [l for l in re.split(r'[;\n]+', t) if l.strip()]
    M = [[float(x) for x in l.split()] for l in linhas]
    if len({len(l) for l in M}) != 1:
        raise ValueError("Todas as linhas da matriz precisam ter o mesmo número de elementos.")
    return np.array(M, dtype=float)


def _expandir_mais_menos(item):
    """'-2±1j' -> ['-2+1j', '-2-1j'] ; '±0.5±0.5j' -> 4 itens."""
    i = item.find('±')
    if i < 0:
        return [item]
    return (_expandir_mais_menos(item[:i] + '+' + item[i + 1:]) +
            _expandir_mais_menos(item[:i] + '-' + item[i + 1:]))


def ler_polos(texto):
    """
    Polos separados por ';', quebra de linha, ', ' (vírgula seguida de espaço) ou ' e '.
    Vírgula colada no número é decimal. Aceita i ou j, e '±'.
    Ex.: '-2 ± 1i; -10'   '-1,0 ± 0,1i, -5 e -12'   '±0,5 ± 0,5i'
    """
    t = texto.strip()
    if not t:
        raise ValueError("Informe os polos.")
    t = t.replace('+-', '±').replace('+/-', '±')
    itens = [x for x in re.split(r';|\n|,\s+|\s+e\s+', t) if x.strip()]
    polos = []
    for it in itens:
        it = it.replace(' ', '').replace(',', '.').replace('i', 'j')
        it = re.sub(r'(?<![\d.])j', '1j', it)
        for parte in _expandir_mais_menos(it):
            try:
                polos.append(complex(parte))
            except ValueError:
                raise ValueError(f"Não entendi o polo '{parte}'.")
    # polos complexos precisam vir com o conjugado
    restantes = list(polos)
    while restantes:
        p = restantes.pop(0)
        if abs(p.imag) > 1e-12:
            par = [q for q in restantes if abs(q - p.conjugate()) < 1e-9]
            if not par:
                raise ValueError(f"O polo {p} precisa do conjugado (use ± para gerar o par).")
            restantes.remove(par[0])
    return polos


# ======================================================================
# POLINÔMIOS E MATRIZES
# ======================================================================
def poli_de_polos(polos):
    """Coeficientes [1, α1, ..., αn] de Δ(s) = Π(s - p_i)."""
    return np.real_if_close(np.poly(polos), tol=1e6).real


def poli_caracteristico(A):
    """Coeficientes de det(sI - A)."""
    return np.real_if_close(np.poly(A), tol=1e6).real


def q_de_A(coefs, A):
    """q(A) = A^n + α1 A^(n-1) + ... + αn I, e as potências usadas."""
    n = A.shape[0]
    potencias = [np.eye(n)]
    for _ in range(len(coefs) - 1):
        potencias.append(potencias[-1] @ A)
    grau = len(coefs) - 1
    q = sum(c * potencias[grau - i] for i, c in enumerate(coefs))
    return q, potencias


def matriz_controlabilidade(A, B):
    n = A.shape[0]
    cols = [B]
    for _ in range(n - 1):
        cols.append(A @ cols[-1])
    return np.hstack(cols), cols


def matriz_observabilidade(A, C):
    n = A.shape[0]
    linhas = [C]
    for _ in range(n - 1):
        linhas.append(linhas[-1] @ A)
    return np.vstack(linhas), linhas


def posto(M, tol=1e-9):
    return int(np.linalg.matrix_rank(M, tol=tol))


# ======================================================================
# FORMAS CANÔNICAS
# ======================================================================
def formas_canonicas(num, den):
    """
    A partir de G(s) = num/den. Normaliza den para mônico (s^n + α1 s^(n-1) + ... + αn)
    e escreve num em grau n: b0 s^n + b1 s^(n-1) + ... + bn.
    Se b0 ≠ 0 (função própria), D = b0 e β_i = b_i - α_i b0.
    """
    num, den = np.poly1d(num), np.poly1d(den)
    if num.order > den.order:
        raise ValueError("G(s) imprópria: o grau do numerador não pode passar o do denominador.")
    a0 = den.coeffs[0]
    alfa = den.coeffs / a0                      # [1, α1, ..., αn]
    n = den.order
    b = np.concatenate([np.zeros(n + 1 - len(num.coeffs)), num.coeffs]) / a0
    D = b[0]
    beta = b[1:] - alfa[1:] * D                 # [β1, ..., βn]

    Ac = np.zeros((n, n))
    if n > 1:
        Ac[:-1, 1:] = np.eye(n - 1)
    Ac[-1, :] = -alfa[1:][::-1]                 # [-αn ... -α1]
    Bc = np.zeros((n, 1)); Bc[-1, 0] = 1
    Cc = beta[::-1].reshape(1, n)               # [βn ... β1]

    Ao = Ac.T.copy()
    Bo = beta[::-1].reshape(n, 1)
    Co = np.zeros((1, n)); Co[0, -1] = 1
    return {"alfa": alfa, "beta": beta, "D": D, "n": n,
            "controlavel": (Ac, Bc, Cc), "observavel": (Ao, Bo, Co)}


# ======================================================================
# ANÁLISE
# ======================================================================
def analisar(A, B, C, discreto=False):
    coefs = poli_caracteristico(A)
    autovalores = np.linalg.eigvals(A)
    if discreto:
        estavel = all(abs(l) < 1 - 1e-12 for l in autovalores)
    else:
        estavel = all(l.real < -1e-12 for l in autovalores)
    U, colsU = matriz_controlabilidade(A, B)
    V, linV = matriz_observabilidade(A, C)
    n = A.shape[0]
    return {"coefs": coefs, "autovalores": autovalores, "estavel": estavel,
            "U": U, "colsU": colsU, "posto_U": posto(U), "controlavel": posto(U) == n,
            "V": V, "linV": linV, "posto_V": posto(V), "observavel": posto(V) == n,
            "potencias": q_de_A(coefs, A)[1]}


# ======================================================================
# ACKERMANN
# ======================================================================
def ackermann_K(A, B, polos):
    """u = Kx ; A + BK com os polos dados ; K = -[0..1] U^-1 q_c(A)."""
    n = A.shape[0]
    if B.shape != (n, 1):
        raise ValueError(f"B precisa ser uma coluna com {n} linhas.")
    if len(polos) != n:
        raise ValueError(f"São necessários {n} polos (o sistema tem ordem {n}); foram dados {len(polos)}.")
    coefs = poli_de_polos(polos)
    q, pot = q_de_A(coefs, A)
    U, _ = matriz_controlabilidade(A, B)
    if posto(U) < n:
        raise ValueError(f"Sistema não controlável (posto de U = {posto(U)} < {n}): "
                         "não é possível alocar todos os polos.")
    Uinv = np.linalg.inv(U)
    e = np.zeros((1, n)); e[0, -1] = 1
    K = -e @ Uinv @ q
    return {"coefs": coefs, "q": q, "potencias": pot, "U": U, "detU": np.linalg.det(U),
            "Uinv": Uinv, "linha": -e @ Uinv, "K": K, "Acl": A + B @ K,
            "polos_mf": np.linalg.eigvals(A + B @ K)}


def ackermann_L(A, C, polos):
    """A - LC com os polos dados ; L = q_o(A) V^-1 [0..1]^T."""
    n = A.shape[0]
    if C.shape != (1, n):
        raise ValueError(f"C precisa ser uma linha com {n} elementos.")
    if len(polos) != n:
        raise ValueError(f"São necessários {n} polos; foram dados {len(polos)}.")
    coefs = poli_de_polos(polos)
    q, pot = q_de_A(coefs, A)
    V, _ = matriz_observabilidade(A, C)
    if posto(V) < n:
        raise ValueError(f"Sistema não observável (posto de V = {posto(V)} < {n}): "
                         "não é possível projetar o observador.")
    Vinv = np.linalg.inv(V)
    e = np.zeros((n, 1)); e[-1, 0] = 1
    L = q @ Vinv @ e
    return {"coefs": coefs, "q": q, "potencias": pot, "V": V, "detV": np.linalg.det(V),
            "Vinv": Vinv, "coluna": Vinv @ e, "L": L, "Acl": A - L @ C,
            "polos_mf": np.linalg.eigvals(A - L @ C)}


# ======================================================================
# SEGUIDOR DE REFERÊNCIA CONTÍNUO
# ======================================================================
def seguidor_continuo(A, B, C, polos):
    """
    Com integrador (n+1 polos):
        ξ' = r - y ;  u = K x + k_i ξ
        Â = [[A, 0], [-C, 0]] ; B̂ = [B; 0] ; K̂ = [K  k_i] por Ackermann (Â + B̂K̂)
    Sem integrador (n polos, para planta tipo 1):
        u = K x + N r ;  N = -1 / (C (A+BK)^-1 B)
    """
    n = A.shape[0]
    if len(polos) == n + 1:
        Ah = np.block([[A, np.zeros((n, 1))], [-C, np.zeros((1, 1))]])
        Bh = np.vstack([B, [[0.0]]])
        ack = ackermann_K(Ah, Bh, polos)
        Kh = ack["K"]
        K, ki = Kh[:, :n], Kh[0, n]
        Acl = Ah + Bh @ Kh
        Bcl = np.vstack([np.zeros((n, 1)), [[1.0]]])
        Ccl = np.hstack([C, [[0.0]]])
        return {"integrador": True, "Ah": Ah, "Bh": Bh, "ack": ack, "K": K, "ki": ki,
                "Acl": Acl, "Bcl": Bcl, "Ccl": Ccl}
    if len(polos) == n:
        ack = ackermann_K(A, B, polos)
        K = ack["K"]
        Acl = A + B @ K
        dc = (C @ np.linalg.solve(Acl, B))[0, 0]
        if abs(dc) < 1e-12:
            raise ValueError("C(A+BK)^-1 B = 0: não dá para ajustar o ganho de referência N.")
        N = -1 / dc
        return {"integrador": False, "ack": ack, "K": K, "N": N, "dc": dc,
                "Acl": Acl, "Bcl": B * N, "Ccl": C}
    raise ValueError(f"Dê {n + 1} polos (seguidor com integrador) ou {n} polos "
                     f"(sem integrador, ganho de referência N). Foram dados {len(polos)}.")


def simular_continuo(Acl, Bcl, Ccl, t_final=None):
    polos = np.linalg.eigvals(Acl)
    if np.any(polos.real > 1e-9):
        return None
    if t_final is None:
        sig = [abs(p.real) for p in polos if abs(p.real) > 1e-6]
        t_final = min(max(12 / min(sig), 5), 500) if sig else 20
    t = np.linspace(0, t_final, 3000)
    sis = signal.StateSpace(Acl, Bcl, Ccl, np.zeros((1, 1)))
    _, y, _ = signal.lsim(sis, np.ones_like(t), t)
    return t, y


# ======================================================================
# DISCRETIZAÇÃO (ESPAÇO DE ESTADOS)
# ======================================================================
def discretizar_ss(A, B, T):
    """G = e^{AT} ; H = (∫0^T e^{Aτ} dτ) B  (exato, via exponencial de matriz em bloco)."""
    n = A.shape[0]
    M = np.zeros((n + 1, n + 1))
    M[:n, :n] = A
    M[:n, n:] = B
    E = linalg.expm(M * T)
    G, H = E[:n, :n], E[:n, n:]
    return G, H


def discretizar_simbolico(A, B, T):
    """
    Passo a passo com sympy: (sI-A)^-1, e^{At} = L^-1{(sI-A)^-1}, G(T) e H(T).
    Retorna None se sympy não estiver disponível ou demorar demais.
    """
    try:
        import sympy as sp
    except ImportError:
        return None
    s = sp.symbols('s')
    t, tau = sp.symbols('t tau', positive=True)
    autov = np.linalg.eigvals(A)
    if A.shape[0] > 3 or (np.any(np.abs(autov.imag) > 1e-9) and A.shape[0] > 2):
        return None
    As = sp.Matrix(A.shape[0], A.shape[1], lambda i, j: sp.nsimplify(round(A[i, j], 6)))
    Bs = sp.Matrix(B.shape[0], 1, lambda i, j: sp.nsimplify(round(B[i, 0], 6)))
    n = As.shape[0]
    sIA = s * sp.eye(n) - As
    inv = sp.simplify(sIA.inv())
    eAt = sp.simplify((As * t).exp())
    eAt = eAt.applyfunc(lambda x: sp.simplify(sp.re(sp.expand_complex(x))) if x.has(sp.I) else x)
    integral = eAt.subs(t, tau).applyfunc(lambda x: sp.integrate(x, (tau, 0, t)))
    integral = sp.simplify(integral)
    Ts = sp.nsimplify(T)
    return {"sIA": sIA, "inv": inv, "eAt": eAt, "int": integral,
            "G_exato": sp.simplify(eAt.subs(t, Ts)), "H_exato": sp.simplify(integral.subs(t, Ts) * Bs),
            "latex": sp.latex}


# ======================================================================
# SEGUIDOR DE REFERÊNCIA DISCRETO (Ogata)
# ======================================================================
def seguidor_discreto(G, H, C, polos):
    """
    Planta: x(k+1) = G x(k) + H u(k) ; y = C x
    Integrador: v(k) = v(k-1) + r(k) - y(k)
    Lei: u(k) = -k2 x(k) + k1 v(k)

    Sistema do erro: ξ = [x_e; u_e], ξ(k+1) = Ĝ ξ + Ĥ w,  Ĝ = [[G, H],[0, 0]], Ĥ = [0; 1]
    Na convenção da folha (Ĝ + ĤK̂):  K̂ = -[0 ... 1] W^-1 q(Ĝ)
    Com w = -K̂_Og ξ (Ogata, Ĝ - ĤK̂_Og), K̂_Og = -K̂ e
        [k2  k1] = (K̂_Og + [0 1]) [[G - I, H],[CG, CH]]^-1
    """
    n = G.shape[0]
    if len(polos) != n + 1:
        raise ValueError(f"O seguidor discreto com integrador tem {n + 1} polos; foram dados {len(polos)}.")
    U, _ = matriz_controlabilidade(G, H)
    if posto(U) < n:
        raise ValueError(f"(G, H) não é controlável (posto {posto(U)} < {n}): não é possível projetar o seguidor.")
    Gh = np.block([[G, H], [np.zeros((1, n)), np.zeros((1, 1))]])
    Hh = np.vstack([np.zeros((n, 1)), [[1.0]]])
    ack = ackermann_K(Gh, Hh, polos)           # K̂ na convenção Ĝ + ĤK̂
    Kh = ack["K"]
    Kh_og = -Kh
    M = np.block([[G - np.eye(n), H], [C @ G, C @ H]])
    if abs(np.linalg.det(M)) < 1e-10:
        raise ValueError("A matriz [[G−I, H],[CG, CH]] é singular (a planta tem zero em z = 1): "
                         "não é possível projetar o seguidor com integrador.")
    Minv = np.linalg.inv(M)
    e = np.zeros((1, n + 1)); e[0, -1] = 1
    k = (Kh_og + e) @ Minv
    k2, k1 = k[:, :n], k[0, n]
    # malha fechada no estado [x(k); v(k)]
    GHk = G - H @ k2
    Acl = np.block([[GHk, H * k1], [-C @ GHk, 1 - C @ H * k1]])
    Bcl = np.vstack([np.zeros((n, 1)), [[1.0]]])
    Ccl = np.hstack([C, [[0.0]]])
    return {"Gh": Gh, "Hh": Hh, "ack": ack, "Kh": Kh, "Kh_og": Kh_og, "M": M, "Minv": Minv,
            "k2": k2, "k1": k1, "Acl": Acl, "Bcl": Bcl, "Ccl": Ccl,
            "polos_mf": np.linalg.eigvals(Acl)}


def simular_discreto(Acl, Bcl, Ccl, n_passos=None):
    polos = np.linalg.eigvals(Acl)
    if np.any(np.abs(polos) > 1 + 1e-9):
        return None
    if n_passos is None:
        r = max([abs(p) for p in polos] + [1e-3])
        n_passos = int(min(max(12 / max(-np.log(r), 1e-3), 15), 400)) if r < 1 else 60
    x = np.zeros((Acl.shape[0], 1))
    ys = []
    for _ in range(n_passos):
        ys.append((Ccl @ x)[0, 0])
        x = Acl @ x + Bcl
    return np.arange(n_passos), np.array(ys)
