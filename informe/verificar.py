"""Revisión estática del informe cuando no hay LaTeX a la mano: llaves y entornos balanceados, archivos incluidos que
existen, citas que están en references.bib, referencias cruzadas definidas y cifras (\\num{...}) que existen.

    python informe/verificar.py
"""
import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
errores = []


def leer(ruta):
    return ruta.read_text(encoding="utf-8")


def sin_comentarios(texto):
    return "\n".join(re.sub(r"(?<!\\)%.*", "", linea) for linea in texto.splitlines())


def revisar(archivo):
    texto = sin_comentarios(leer(archivo))
    pila = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", texto):
        if m.group(1) == "begin":
            pila.append(m.group(2))
        elif not pila or pila.pop() != m.group(2):
            errores.append(f"{archivo.name}: \\end{{{m.group(2)}}} no corresponde con su \\begin")
    if pila:
        errores.append(f"{archivo.name}: entornos sin cerrar: {pila}")
    nivel = 0
    for i, c in enumerate(re.sub(r"\\[{}]", "", texto)):
        nivel += (c == "{") - (c == "}")
        if nivel < 0:
            errores.append(f"{archivo.name}: llave de cierre de más")
            break
    if nivel > 0:
        errores.append(f"{archivo.name}: {nivel} llave(s) sin cerrar")
    for m in re.finditer(r"\\(?:input|include)\{([^}]+)\}", texto):
        destino = RAIZ / (m.group(1) if m.group(1).endswith(".tex") else m.group(1) + ".tex")
        if not destino.exists():
            errores.append(f"{archivo.name}: falta {destino.relative_to(RAIZ)}")
    for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", texto):
        if not (RAIZ / m.group(1)).exists():
            errores.append(f"{archivo.name}: falta la figura {m.group(1)}")
    return texto


def main():
    principal = RAIZ / "informe.tex"
    texto = revisar(principal)
    conjunto = texto
    for tabla in sorted((RAIZ / "tablas").glob("*.tex")):
        revisar(tabla)
    bib = leer(RAIZ / "references.bib")
    claves = set(re.findall(r"@\w+\{([^,]+),", bib))
    for m in re.finditer(r"\\cite[tp]?\{([^}]+)\}", conjunto):
        for c in m.group(1).split(","):
            if c.strip() not in claves:
                errores.append(f"cita sin entrada en references.bib: {c.strip()}")
    etiquetas = set(re.findall(r"\\label\{([^}]+)\}", conjunto))
    for m in re.finditer(r"\\(?:ref|pageref)\{([^}]+)\}", conjunto):
        if m.group(1) not in etiquetas:
            errores.append(f"referencia cruzada sin \\label: {m.group(1)}")
    numeros = leer(RAIZ / "numeros.tex") if (RAIZ / "numeros.tex").exists() else ""
    definidas = set(re.findall(r"csname num@([^\\]+)\\endcsname", numeros))
    for m in re.finditer(r"\\num\{([^}]+)\}", conjunto):
        if m.group(1) not in definidas:
            errores.append(f"cifra sin definir en numeros.tex: {m.group(1)}")
    resumen = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", conjunto, re.S)
    if resumen:
        t = re.sub(r"\\num\{[^}]+\}", "0.00", resumen.group(1))
        t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?|[{}$~]", " ", t)
        palabras = len(re.findall(r"\w+", t))
        print(f"resumen: {palabras} palabras (el límite es 300)")
        if palabras >= 300:
            errores.append("el resumen llega a 300 palabras o más")
    print(f"{len(claves)} entradas en la bibliografía, {len(etiquetas)} etiquetas, {len(definidas)} cifras definidas")
    if errores:
        print("\nPROBLEMAS:")
        for e in errores:
            print(" -", e)
        sys.exit(1)
    print("revisión estática sin problemas")


if __name__ == "__main__":
    main()
