# Especificação de estado causal e geração incremental de modelos compilados

Definir a variante incremental de todos os modelos suportados pelo compilador: reutilizar produtores calculados a partir do prefixo recebido e executar somente a continuação necessária quando chegam novos tokens. O objetivo é reduzir recomputação, preservando paridade bit a bit. O formato e o local de armazenamento do estado serão decididos posteriormente.

## Decisões e escopo

Este contrato é geral do compilador, independente da família do modelo, checkpoint, quantização ou backend. Todos os modelos suportados devem oferecer esse comportamento. A arquitetura determina quais produtores causais podem ser reutilizados e quais precisam ser recalculados; não se presume um cache de chaves e valores como representação universal. Estados de atenção, recorrência, convolução e outros produtores devem ser derivados das dependências efetivas de cada arquitetura. A cobertura e a paridade devem ser demonstradas por modelo, sem extrapolar certificados entre arquiteturas ou checkpoints.

A compilação será especializada por comprimento de contexto. Cada comprimento N fixa índices, causalidade e última posição antes da substituição e simplificação incremental. Um roteamento seleciona o cálculo correspondente.

A variante incremental mantém estado explícito pertencente à sessão. Ela complementa a chamada global sem estado e as funções independentes por logit, que continuam recebendo somente embeddings e calculando seu resultado sem ativações externas.

O estado contém resultados causais efetivamente calculados com a entrada recebida. Não contém respostas pré-calculadas nem valores presumidos para tokens futuros. Ganho de desempenho é uma hipótese a comprovar.

## Comportamento esperado

1. Ao receber um prefixo de N tokens, executar o prefill especializado para N, produzir todos os logits da última posição válida e preparar o estado necessário à continuação.
2. Após selecionar o próximo token, obter seu embedding e executar a transição especializada de N para N+1 com o estado anterior e esse embedding.
3. Retornar todos os logits da nova última posição válida e um estado atualizado para N+1.
4. Repetir até encerrar a geração ou atingir o limite de contexto.

Exemplo: o prefill de 3 tokens prepara o estado de 3; o quarto embedding permite a transição 3 para 4. Uma entrada inicial de 6 tokens usa o prefill de 6. Posições ausentes não são preenchidas com zeros nem participam de reduções. Receber vários tokens de uma vez pode usar transições em bloco; essa otimização deve ser comparada com transições unitárias.

## Contrato lógico do estado

Interfaces conceituais, sem impor layout ou ABI:

```text
prefill_N(embeddings[1..N]) -> (logits_N, estado_N)
avancar_N(estado_N, embedding_novo) -> (logits_N+1, estado_N+1)
reset(sessao) -> sessao_vazia
```

O estado deve identificar comprimento consumido, próxima posição e compatibilidade com checkpoint, configuração, compilado, esquema de produtores, dtype e backend. Pode vincular a identidade do prefixo por metadados ou digest, sem exigir reter o texto original. Nenhuma sessão pode consumir estado de outra inadvertidamente.

A continuação aceita apenas estado válido para seu comprimento e contrato. Entradas incompatíveis, estado incompleto, descontinuidade e estouro de contexto devem resultar em erro explícito. Alterar um prefixo invalida os resultados dependentes dele. Truncamento, edição e janela deslizante não são presumidos: exigem contrato e validação próprios.

Reset deve remover a validade do estado anterior. Uma atualização deve ter comportamento definido em caso de falha; não deixar um estado parcialmente atualizado parecer válido.

## Como compilar a continuação

Para cada N, compare estruturalmente os produtores alcançáveis do cálculo de N+1 com os produtores causalmente disponíveis após N. Identifique aqueles necessários à continuação e candidatos ao reaproveitamento. Substitua seus usos por campos explícitos do estado da sessão e simplifique incrementalmente os cálculos restantes.

A identificação precisa considerar proveniência, índices, condições, dtype, reduções e fronteiras de arredondamento. Semelhança algébrica ou textual não prova equivalência numérica. Um produtor não é reutilizável se sua expressão depende de um token ainda ausente.

O resultado final deve conter cálculos compilados e dependências resolvidas, sem executor genérico por camadas ou grafo interpretado. O compilador pode usar representações estruturais para análise; elas não se tornam a arquitetura de inferência.

Procure um conjunto suficiente e econômico de produtores retidos. O menor conjunto por contagem pode não ser o mais rápido: recomputação, transferências, layout e memória devem ser medidos. Preserve as decisões numéricas e a ordem certificada.

Não execute antecipadamente indiscriminadamente os cálculos de todas as posições futuras. A primeira etapa reaproveita o prefixo conhecido; antecipação adicional só entra mediante dependência demonstrada e benchmark.

## Possibilidades de armazenamento ainda em aberto

| Possibilidade | Uso potencial | Questões a medir |
| --- | --- | --- |
| Buffers em RAM por sessão | Campos causais acessados pela CPU | Layout, alocação, cópias e crescimento por token |
| Buffers no dispositivo por sessão | Produtores reutilizados pela GPU, incluindo Metal na plataforma Apple | Sincronização, modo de armazenamento, transferências e residência |
| Estado híbrido CPU e dispositivo | Metadados na CPU e produtores no dispositivo | Custo de coerência, cópias e fronteiras entre cálculos |
| Arena contígua tipada com offsets | Layout definido por especialização | Capacidade, estabilidade dos offsets e desperdício |
| Blocos ou páginas alocados conforme crescimento | Contextos e sessões de tamanhos variados | Fragmentação, indireção e custo de acesso |
| Estado serializado em arquivo ou mmap | Retomada opcional de sessões | Compatibilidade, integridade, I/O e retenção |
| Compartilhamento de prefixos imutáveis | Sessões com prefixo idêntico | Identidade exata, isolamento e cópia ao divergir |

Essas opções não são mutuamente exclusivas. Nenhuma está escolhida. Memória unificada não elimina custos de acesso ou sincronização. Persistência em disco e compartilhamento entre sessões são extensões opcionais; não são requisitos da primeira implementação.

## Validação e critérios de aceite

Compare a variante incremental com a referência original e com a função sem estado para a mesma sequência efetiva de embeddings, usando o mesmo dtype e backend certificado. A seleção de tokens deve ser controlada para que variantes recebam entradas idênticas.

- Comparar todos os logits bit a bit após prefill e após cada transição, registrando divergências, hashes e domínio.
- Começar com N=1, N=3 e N=6; ampliar para comprimentos adicionais, fronteiras e limite de contexto. Não extrapolar a certificação dos comprimentos testados.
- Comparar prefill completo com processamento unitário e, quando implementado, em blocos.
- Verificar que acrescentar tokens não altera produtores anteriores que sejam causalmente invariantes e declarados reutilizáveis.
- Testar reset, duas sessões intercaladas, continuação incompatível, alteração de prefixo, falhas de atualização e limite de contexto.
- Para cada função independente por logit, preservar a execução a partir apenas dos embeddings, sem exigir o estado incremental.
- Atualizar o mapa de testes e executar smoke e regressão proporcionais.

Aceite funcional exige execução real do artefato compilado com dependências resolvidas, pesos incorporados e paridade demonstrada no escopo declarado. Emissão de código ou testes isolados de produtores não substituem essa evidência.

## Métricas e comparação

Compare chamada global sem estado, funções independentes e variante incremental sob condições equivalentes, separando prefill e geração. Registre hardware, backend, dtype, hashes, comprimentos, número de sessões, concorrência, aquecimento e repetições.

Meça latência de prefill, tokens de prefill por segundo, primeiro token com fronteira explícita, latência de cada continuação, tokens gerados por segundo, memória residente e pico, memória por sessão e crescimento por token, tamanho do binário e tempo de compilação. Diferencie entrada por embeddings e chat por texto; inclua tokenização e lookup apenas nas medições que declarem essa fronteira.

Registre produtores e operações reaproveitados, recalculados e retidos; bytes de estado; cópias e sincronizações; custo do roteamento. Compare execução fria e aquecida. Limite concorrência ao consumo real da máquina.

A implementação satisfaz o contrato com paridade; a escolha de layout e a vantagem de performance dependem das medições. Não declarar benefício de cache, Metal ou mapeamento somente pela arquitetura proposta.

## Etapas e decisões posteriores

1. Inventariar produtores reutilizáveis para comprimentos iniciais e definir o esquema lógico do estado, sem fixar sua representação física.
2. Implementar prefill e uma transição especializada, validando paridade executável.
3. Ampliar comprimentos e sessões, preservando emissão incremental e retomada verificável.
4. Comparar candidatos de armazenamento e escolher por tempo, memória e paridade.
5. Integrar a variante escolhida ao chat autocontido, mantendo as variantes sem estado e independentes.

Permanecem abertas: layout físico, propriedade dos buffers, atualização em lugar ou novo estado, estratégia de capacidade, CPU versus GPU conforme o backend, persistência, compartilhamento de prefixos e transições em bloco. A implementação será conduzida na tarefa principal; esta especificação não a inicia nem altera seu estado.
