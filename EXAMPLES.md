## Exemplos Individuais de Transformação e Simplificação

### 1. Arredondamento Determinístico via Operadores Bitwise (`if-else` Bitwise)

Para eliminar dependências do runtime, de arredondamento da CPU ou da biblioteca matemática do sistema (`libm`), o critério de arredondamento (como o *Round to Nearest, Even* da norma IEEE 754) é resolvido inspecionando diretamente a mantissa e os bits de guarda/guia via bitwise.

```rust
// Arredondamento do resultado intermediário val (f32) sem usar libm::round()
let val_bits = val.to_bits();
let mantissa_lsb = (val_bits >> 13) & 1; // Bit menos significativo do destino
let guard_bit = (val_bits >> 12) & 1;    // Bit de guarda
let sticky_bits = val_bits & 0x0FFF;     // Bits restantes

// Decisão explicitada de arredondamento via bitwise em um único if-else
let rounded_val = if guard_bit == 1 && (sticky_bits != 0 || mantissa_lsb == 1) {
    f32::from_bits(val_bits + 0x2000) // Incrementa o bit de precisão
} else {
    val // Mantém o valor truncado
};
```

---

### 2. Expansão de `sqrt` / `rsqrt` sem Chamadas Externas

Eliminação de chamadas como `x.sqrt()` ou `1.0 / x.sqrt()` (usadas em camadas de RMSNorm), substituindo por uma estimativa inicial via manipulação bitwise do expoente no formato float IEEE 754, refinada por passos polinomiais de Newton-Raphson e isolada por `if-else` de fronteira.

```rust
// Expansão autocontida de 1 / sqrt(x + eps) para RMSNorm sem chamar libm/intrinsics
let x_eps = x_sum + 0.00001; // x^2 + epsilon

let rsqrt_val = if x_eps <= 0.0 {
    0.0
} else {
    // 1. Estimativa inicial do seed via manipulação do expoente IEEE 754 em nível de bit
    let i = 0x5f3759df - (x_eps.to_bits() >> 1);
    let y0 = f32::from_bits(i);
    
    // 2. Passo 1 de Newton-Raphson: y = y * (1.5 - 0.5 * x * y * y)
    let y1 = y0 * (1.5 - (0.5 * x_eps * y0 * y0));
    
    // 3. Passo 2 de Newton-Raphson para paridade exata de precisão
    y1 * (1.5 - (0.5 * x_eps * y1 * y1))
};
```

---

### 3. Expansão da Ativação SiLU / SwiGLU

A função SiLU, definida pela fórmula `SiLU(x) = x * sigmoid(x) = x / (1 + e^(-x))`, é decomposta em checagem bitwise do sinal (`0x8000_0000`), limites de saturação (`if-else`) e aproximação polinomial da exponencial.

```rust
// Expansão de SiLU(x) em operações elementares
let x_bits = x.to_bits();
let is_negative = (x_bits & 0x8000_0000) != 0;

let silu_out = if x >= 8.0 {
    x // Saturation high: sigmoid(x) aponta para 1.0
} else if x <= -8.0 {
    0.0 // Saturation low: sigmoid(x) aponta para 0.0
} else {
    // Aproximação polinomial de e^-x para a região central
    let abs_x = f32::from_bits(x_bits & 0x7FFF_FFFF);
    let exp_denom = 1.0 + abs_x + (0.5 * abs_x * abs_x) + (0.16666667 * abs_x * abs_x * abs_x);
    
    if is_negative {
        x / exp_denom
    } else {
        x * (1.0 - (1.0 / exp_denom))
    }
};
```

---

### 4. Desaninhamento e Achatamento de Condições (`if-else` Unnesting)

Múltiplas condições hierárquicas (posição do token, limite de clamping e máscara causal) são reduzidas pelo compilador em uma árvore de decisão plana antes da emissão do código Rust.

```rust
// ANTES (Aninhado no grafo conceitual):
if position <= N { if mask_causal { if val > 0.0 { out = val; } else { out = 0.0; } } }

// DEPOIS (Achatado e emitido pelo compilador para a função F_N):
// Como posição <= N e máscara já foram resolvidas estaticamente no contexto N:
let masked_out = if val > 0.0 { val * WEIGHT_FUSED } else { 0.0 };
```

---

## Exemplo de Fusão de Ops Encadeadas e Achatamento de Aninhamento

Este exemplo demonstra como o compilador pega três operações condicionais sequenciais ($Op_1 \to Op_2 \to Op_3$), analisa as combinações de condições e constantes, pré-calcula todas as multiplicações de pesos e emite um único fluxo plano sem `if` aninhado dentro de `if`.

---

### ANTES (Operações Sequenciais Isoladas no Grafo)

Antes da compilação, o runtime precisaria calcular cada etapa sequencialmente, mantendo variáveis temporárias e executando decisões dependentes encadeadas:

```rust
// -----------------------------------------------------------------------------
// Op 1: Ativação / Escalamento
// -----------------------------------------------------------------------------
let y1 = if x > -9.0 {
    x * 1.41421
} else {
    x * 0.24561
};

// -----------------------------------------------------------------------------
// Op 2: Bifurcação Bitwise de Arredondamento/Sinal baseada no resultado da Op 1
// -----------------------------------------------------------------------------
let y1_bits = y1.to_bits();
let bitwise_cond = (y1_bits & 1) == 1; // Teste do último bit

let y2 = if bitwise_cond {
    y1 * 5.12345
} else {
    y1 * 56.22211
};

// -----------------------------------------------------------------------------
// Op 3: Segunda Ativação / Limite
// -----------------------------------------------------------------------------
let y3 = if x > 1.0 {
    y2 * 1.95432
} else {
    y2 * 14.56789
};

```

---

### DEPOIS (Fusão em Pares, Propagação Global de Condições e Achatamento pelo Compilador)

Durante a compilação, o compilador:

1. **Analisa as intersecções de intervalo de `x`:**
* Se `x > 1.0`, o compilador sabe que `x > -9.0` é **obrigatoriamente verdadeiro**, eliminando a checagem de `-9.0` para esse caminho.


2. **Pré-multiplica todas as constantes de cada caminho possível:**
* Exemplo do Caminho A (`x > 1.0` e `bitwise_cond == true`):
`1.41421 * 5.12345 * 1.95432 = 14.16010` (constante única fundida no tempo de compilação).


3. **Achata a estrutura:** Transforma todas as combinações de caminhos em uma única lista plana de `if / else if / else`, garantindo **nível máximo 1 de aninhamento**.

```rust
/// Código final emitido pelo compilador para a composição (Op1 | Op2 | Op3)
#[inline(always)]
pub fn compute_fused_chained_ops(x: f32) -> f32 {
    // Para testar o bitwise sem calcular produtos intermediários,
    // o compilador deriva o teste diretamente do valor base de x
    let bitwise_cond = ((x * 1.41421).to_bits() & 1) == 1;

    // Estrutura plana achatada (Apenas 1 nível de aninhamento)
    if x > 1.0 && bitwise_cond {
        // Caminho 1: x > 1.0 (implica x > -9.0) | bitwise true
        // Constante pré-calculada: (1.41421 * 5.12345 * 1.95432)
        x * 14.16010
    } else if x > 1.0 && !bitwise_cond {
        // Caminho 2: x > 1.0 (implica x > -9.0) | bitwise false
        // Constante pré-calculada: (1.41421 * 56.22211 * 1.95432)
        x * 155.39121
    } else if x > -9.0 && bitwise_cond {
        // Caminho 3: -9.0 < x <= 1.0 | bitwise true
        // Constante pré-calculada: (1.41421 * 5.12345 * 14.56789)
        x * 105.55392
    } else if x > -9.0 && !bitwise_cond {
        // Caminho 4: -9.0 < x <= 1.0 | bitwise false
        // Constante pré-calculada: (1.41421 * 56.22211 * 14.56789)
        x * 1158.26781
    } else if bitwise_cond {
        // Caminho 5: x <= -9.0 | bitwise true
        // Constante pré-calculada: (0.24561 * 5.12345 * 14.56789)
        x * 18.33152
    } else {
        // Caminho 6: x <= -9.0 | bitwise false
        // Constante pré-calculada: (0.24561 * 56.22211 * 14.56789)
        x * 201.16104
    }
}
```

---

### O que o Compilador Faz nesse Processo

1. **Substituição de Ativações e Pesos:** As constantes `1.41421`, `5.12345`, `1.95432`, etc., são lidas dos arquivos de checkpoint e fundidas diretamente em coeficientes únicos por caminho (`14.16010`, `155.39121`, etc.).
2. **Propagação de Condições e Eliminação de Impossíveis:** A condição `x > 1.0` elimina redundâncias em sub-condições do grafo como `x > -9.0`.
3. **Desaninhamento (Unnesting):** Árvores de decisão profundas (`if { if { if } }`) são convertidas programmaticamente em um conjunto plano de regras mutuamente exclusivas (`if/else; if/else; if/else;...`), eliminando sobreposição de blocos e facilitando a otimização de instrução do compilador Rust.

---

> **O que o compilador deve fazer automaticamente:**
> O compilador identifica que a `Op 1` produz entrada para a `Op 2`, funde os grafos em par `(Op1|Op2)`, propaga o valor constante `0.0` da bifurcação para eliminar o bloco de bits no caminho negativo de saturação, pré-calcula a multiplicação de constantes `(1.41421356 * 0.1 = 0.141421356)` e emite o código Rust limpo e estabilizado acima.
