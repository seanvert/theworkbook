# TheWorkbook

**English** · [Português (BR)](README.pt.md)

Gerador dinâmico de cadernos de exercícios de matemática por **fusão de
conceitos**: exercícios em que dois conceitos interagem dentro de um único
problema, com papéis (estrutura / lente / restrição) deliberadamente
trocados para que nenhum reflexo único resolva tudo.
Veja [`SPEC.md`](SPEC.md) (design, em inglês) e [`PLAN.md`](PLAN.md) (fases)
e [`FUVEST_COVERAGE.md`](FUVEST_COVERAGE.md) (cobertura do programa FUVEST).

Fatias implementadas até aqui: **Álgebra Linear + Recorrências / Cadeias de
Markov** (2×2 / 2 estados), **Pré-Cálculo** (funções racionais, exp/log,
trigonométricas, sequências/séries), **Cálculo** (polinômios a partir das
raízes da derivada, junções por partes, área entre curvas, um modelo de EDO
de primeira ordem, além de lentes de derivada/integral/limite nas funções de
pré-cálculo), **Regras de Álgebra** (leis de expoentes/radicais/logaritmos:
simplificar, expandir/condensar, racionalizar, avaliar, resolver), a fatia
**FUVEST** (matemática financeira, grandezas/unidades/notação científica,
modular/quadrática/afim/composição, geometria analítica, geometria plana e
espacial, contagem/probabilidade/estatística), **problemas fusionados**
(`fused_problem`: itens de dois conceitos em que a parte (b) depende da
parte (a) — é o que `--fuvest` gera) e **fusão quadrática**
(`quadratic_fusion`: equações quadráticas combinadas com cada um dos outros
tópicos) — **516 combinações válidas** (estrutura × lente × restrição) no
total, 26 estruturas.
Stack: Python + SymPy + NumPy + SQLite + Jinja2 + MCP SDK (servidor stdio).

## Instalação

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"   # ou: .venv/bin/pip install sympy numpy jinja2 pytest mcp
```

## Uso (CLI)

```bash
# Gerar um caderno a partir de uma semente explícita (reproduzível para sempre)
.venv/bin/theworkbook gen --seed 42 --count 6 --difficulty 2 --out-dir out

# Uma fusão específica (estrutura × lente × restrição)
.venv/bin/theworkbook gen --seed 7 \
  --structure recurrence_2d --lens geometric --constraint convergent --out-dir out

# Pré-cálculo: funções trigonométricas / racionais / sequências
.venv/bin/theworkbook gen --seed 42 --count 6 --structure trig_function --out-dir out-precalc
.venv/bin/theworkbook gen --seed 5 --structure rational_function --lens partial_fractions --constraint has_hole
.venv/bin/theworkbook gen --seed 9 --structure seq_series --lens equation --constraint alternating

# Cálculo: polinômios, junção por partes, EDO
.venv/bin/theworkbook gen --seed 42 --count 6 --structure polynomial --out-dir out-calculus
.venv/bin/theworkbook gen --seed 3 --structure piecewise_function --lens parameter_continuity --constraint corner_at_junction
.venv/bin/theworkbook gen --seed 4 --structure ode_model --lens long_term --constraint stable_equilibrium

# Regras de álgebra: logaritmos, radicais, expoentes
.venv/bin/theworkbook gen --seed 42 --count 6 --structure logarithms --out-dir out-rules
.venv/bin/theworkbook gen --seed 5 --structure radicals --lens rationalize --constraint cube_roots
.venv/bin/theworkbook gen --seed 6 --structure exponents --lens missing_exponent --constraint fractional_exponents

# Fatia FUVEST: geometria plana/espacial, probabilidade, sistemas lineares
.venv/bin/theworkbook gen --seed 42 --count 6 --structure plane_geometry --out-dir out-fuvest
.venv/bin/theworkbook gen --seed 7 --structure counting_probability --lens conditional_probability --constraint without_replacement
.venv/bin/theworkbook gen --seed 8 --structure analytic_geometry --lens linear_system --constraint integer_coordinates

# Caderno FUVEST balanceado: só problemas fusionados de dois conceitos,
# 5 por bloco do programa, em ordem de bloco
.venv/bin/theworkbook gen --fuvest --seed 2027 --count 25 --out-dir out-fuvest-workbook

# O mesmo caderno FUVEST em português (pt) ou espanhol (es);
# fora do inglês, hoje estão traduzidos fused_problem (--fuvest) + quadratic
.venv/bin/theworkbook gen --fuvest --lang pt --seed 2027 --count 25 --out-dir out-fuvest-pt
.venv/bin/theworkbook gen --lang pt --seed 42 --count 8 --structure quadratic --out-dir out-quadratic-pt

# Equações quadráticas fusionadas com cada outro tópico (um exercício por tópico)
.venv/bin/theworkbook gen --seed 42 --count 17 --structure quadratic_fusion --out-dir out-quadratic-fusion

# Conjunto ponderado pelo histórico (pareamentos fracos voltam com mais frequência)
.venv/bin/theworkbook build-set --seed 99 --count 8 --out-dir out

# Registrar uma tentativa e ver os pesos
.venv/bin/theworkbook mark \
  --item-id "markov_2state/eigen/stochastic/42117" --status wrong \
  --error-type cue_selection --seconds 180
.venv/bin/theworkbook stats

# Repetir um item a partir da semente (checagem byte a byte) / verificar todos
.venv/bin/theworkbook replay --item-id <id>
.venv/bin/theworkbook verify --all
```

Saída em `--out-dir`: `workbook.md` (só enunciados, sem vazamento de
soluções), `answers.md` (gabarito recolhível: dicas → passos → resposta),
`resolutions.md` (cada enunciado seguido da resolução completa) e
`items.json` (registros canônicos). Os itens também ficam no banco SQLite
(`--db`, padrão `workbook.db`).

### Exemplo real de saída

```bash
.venv/bin/theworkbook gen --fuvest --lang pt --seed 2027 --count 5 --out-dir out-exemplo-pt
```

Problema 1 gerado (`out-exemplo-pt/workbook.md`):

> No final de cada período, um depósito de $20000$ é feito em uma conta que
> rende 10\% por período, a juros compostos. (a) Mostre que os valores
> acumulados dos depósitos formam uma progressão geométrica e indique sua
> razão. (b) Determine o saldo da conta logo após o 5-º depósito (soma de
> uma série geométrica).

Resposta (em `resolutions.md`): (a) razão $\frac{11}{10}$; (b) $FV = 122102$
— matemática financeira **+** soma de PG geométrica no mesmo problema.

## Servidor MCP (para agentes: OpenCode, Claude Code, …)

As mesmas operações são expostas como ferramentas MCP via stdio
(`theworkbook-mcp`), compartilhando a camada `service.py` com a CLI.
No **OpenCode**, adicione ao `~/.config/opencode/opencode.json`:

```json
{
  "mcp": {
    "servers": {
      "theworkbook": {
        "type": "local",
        "command": ["/home/arch/projetos/theworkbook/.venv/bin/theworkbook-mcp"],
        "environment": { "THEWORKBOOK_WORKSPACE": "/home/arch/projetos/theworkbook" },
        "enabled": true
      }
    }
  }
}
```

Em clientes com formato genérico (`mcpServers`), o equivalente é
`"command": "theworkbook-mcp"` (com o pacote instalado via
`pipx install theworkbook` ou `pip install -e .`) e o mesmo
`THEWORKBOOK_WORKSPACE` no bloco `env`. Reinicie o cliente para carregar o
servidor.

Ferramentas: `catalog`, `generate_set` (inclui `fuvest=true` para problemas
fusionados de dois conceitos e `lang` para pt/es), `build_history_set`,
`mark_attempt`, `stats`, `list_items`, `get_item`, `replay_item`,
`verify_items`. Todos os caminhos ficam confinados ao
`THEWORKBOOK_WORKSPACE` (padrão: diretório de trabalho do servidor), a
geração é limitada a 100 itens por chamada, e as ferramentas que alteram
estado (gerar/marcar) passam pelas aprovações usuais do seu cliente.

Exemplos de pedidos ao agente (com o MCP conectado):

- *"Gere um workbook FUVEST de 10 questões fusionadas em português."*
- *"Monte um conjunto ponderado pelo meu histórico e me diga quais são meus
  pares de conceitos mais fracos."*
- *"Marque o problema `fused_problem/finance_log_doubling/none/512339063`
  como errado, erro de seleção de pista, em 95 segundos — e confirme com
  replay e verify."*

## Idiomas

`--lang en|pt|es` (CLI), `lang=` (serviço/MCP) e a tag `lang` no item
registram o idioma; o replay reaplica o idioma do item armazenado.
Fora do inglês, hoje estão traduzidos os templates `fused_problem`
(caminho `--fuvest`, com enunciados/dicas/passos/respostas completos) e a
estrutura `quadratic`. As demais estruturas ainda são só em inglês e
rejeitam `lang != "en"` com erro explícito, em vez de emitir inglês
silenciosamente — a tradução é feita estrutura por estrutura com o helper
`_tr` nos builders.

## Testes

```bash
.venv/bin/python -m pytest
```

## Layout

```
src/theworkbook/
  ir.py          IR do item (dataclass, papéis, validação)
  generators.py  amostradores com restrições + builders de troca de papéis (estrutura × lente × restrição)
  oracle.py      verificação simbólica independente + checagem NumPy
  store.py       SQLite de itens/tentativas + pesos por combinação
  selection.py   montagem de conjuntos ponderada pelo histórico
  render.py      renderização Jinja2 (workbook/answers/resolutions)
  service.py     camada de aplicação compartilhada (CLI + MCP + futura GUI)
  mcp_server.py  servidor MCP stdio (`theworkbook-mcp`): catalog/generate/mark/stats/replay/verify
  cli.py         gen / build-set / mark / stats / replay / verify (wrapper fino sobre o serviço)
  templates/     workbook.md.j2, answers.md.j2, resolutions.md.j2
tests/           testes de propriedade (replay, invariantes, rejeição de adulteração, ponderação, renderização)
```
