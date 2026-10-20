## Objetivo

Construir um **compilador genérico** capaz de processar arquivos de checkpoint (safetensors + config.json + demais arquivos necessários) e gerar um código **Rust**, eliminando a estrutura de execução tradicional de runtime/LLM. 

A função final gerada pelo compilador deve ser autocontida, receber uma String de entrada (prompt) e retornar uma String de saída com o **próximo token**, incorporando todo o pipeline necessário (tokenizer, embedding lookup, cálculo de logits, amostragem/decodificação e detokenizer). A meta principal é a geração do próximo token.

---

## Arquitetura de Especialização (F_N)

Para cobrir o limite de contexto C (ex: C = 262144 no Qwen), o compilador deve gerar especializações por comprimento de entrada 1 ≤ N < C:

1. **Roteamento por Comprimento (F_N):** Para cada comprimento N, o código Rust gerado roteia a entrada diretamente para a função especializada F_N.
2. **Cálculo de Logits da Última Posição:** A função F_N calcula exclusivamente o vetor de logits correspondente à última posição válida (N), cuja atenção já incorpora todas as contribuições causais dos tokens anteriores.
3. **Funções por Logit (F_N,j):** Cada logit j possui sua representação funcional direta F_N,j, operando com pesos e constantes totalmente substituídos e incorporados. A computação de cada logit incorpora as bifurcações (if-else / decisões bitwise) derivadas de funções não lineares e arredondamentos.

---

## Processo de Compilação, Substituição e Simplificação

O agente é responsável por **desenvolver o compilador**, e não por efetuar cálculos ou simplificações manuais. A fatoração e a simplificação algébrica são executadas programmaticamente via manipulação simbólica (SymPy / álgebra computacional).

### Expansão de Operações e Bifurcações (If-Else / Bitwise)
Antes e durante o processo de substituição, todas as operações não elementares devem ser totalmente expandidas:
- **Funções Especiais e Ativações:** Funções de ativação (SiLU, GELU, ReLU, etc.), exponencial (`exp`), raiz (`sqrt`), inverso da raiz (`rsqrt`), conversões de tipo e arredondamentos devem ser decompostas em operações elementares (aritméticas e bitwise) e decisões explícitas (`if-else`).
- **Tratamento de Decisões:** Essas bifurcações participam do Grafo de Dependência e passam pelo mesmo processo de propagação de condições e simplificação. Condições redundantes, constantes ou impossíveis devem ser eliminadas à medida que os blocos estabilizam.

A substituição de pesos e a simplificação das expressões devem seguir estritamente as etapas paralelas descritas abaixo:

### Etapa 1: Identificação e Simplificação de Operações Compartilhadas
1. **Mapeamento:** Mapear e agrupar todas as operações (Ops) e subexpressões intermediárias que são compartilhadas por múltiplos logits no grafo de dependência.
2. **Composição e Simplificação em Pares (Paralelizada):**
   - Compor as Ops compartilhadas em pares (ex: a sequência 1 → 2 → 3 → 4 é agrupada em (1|2) e (3|4), resultando na composição ((1|2)|(3|4)), isso, até que todas as Ops se tornem apenas uma).
   - Aplicar simplificação algébrica e fatoração global a cada par até a estabilização do bloco (tornando as N Ops em uma única).
   - **Toda a execução deste processo de composição e simplificação de pares compartilhados deve ser paralelizado pelo compilador.**

### Etapa 2: Composição e Simplificação Específica por Logit
1. **Substituição por Logit:** Após a estabilização das operações compartilhadas, realizar a substituição dos pesos e valores nas expressões individuais de cada logit de F_N, fazendo uso dos blocos já simplificados das Ops compartilhadas.

### **Processamento em Pares (Paralelizado):**
   - Agrupar e compor em pares as operações restantes do cálculo individual de cada logit.
   - Fatorar e simplificar cada par até a estabilização final da expressão daquele logit.
   - **Toda a fase por logit deve ser paralelizado pelo compilador.**

### Regras de Álgebra
- Transformações e simplificações algébricas aplicam-se uniformemente ao grafo. A correção matemática da implementação compilada garante a fidelidade dos valores finais sem degradação do modelo.

---

## Contrato de Execução e Código Gerado (Rust)

- **Linguagem Alvo:** O compilador deve emitir código Rust completo, limpo e compilável.
- **Assinatura:** A função compilada principal recebe String e retorna uma String do novo token.
- **Inclusão de Opções:** Parâmetros de geração, templates e configurações de execução são consolidados antes da compilação, para que a compilação já inclua eles, sempre operando na capacidade máxima do modelo a ser compilado, e fazendo com que as únicas variáveis dentro da F_N final sejam os valores dos embedings de entrada.

---

## Validação e Critério de Aceite

- **Critério Único de Validação:** O artefato final compilado é validado **exclusivamente comparando os valores dos logits finais** gerados contra os valores dos logits produzidos pelo modelo original de referência para a mesma entrada.
- **Escopo Simplificado:** Não são necessárias validações internas de estados intermediários, ativações de camadas intermediárias ou checagens estritas de representação bit a bit no nível de instrução do hardware. Se os valores dos logits baterem com o modelo original, a validação está concluída com sucesso.

---

## Infraestrutura e Execução Remota

- **Compilação no Colab:** Executar as rotinas de compilação, simplificação e validação no ambiente remoto do Colab via colab_cli disponível no Access Broker.
- **Máquina Local:** Reservada apenas para edição de código do compilador, coordenação de arquivos e tarefas leves.
- **Proibido:** Fica declarado a proibição de o resultante final chamar diretamente qualquer implementação nativa de funções matemáticas, como sqrt, exp e etc.

---

## Exemplos

- Veja em **EXAMPLES.md**.
