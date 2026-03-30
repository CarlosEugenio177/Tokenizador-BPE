# Laboratório 6 - Tokenizador BPE e WordPiece

## Autor
Carlos Eugênio

---

## Descrição do Projeto

Este projeto foi desenvolvido como parte da disciplina de Tópicos em Inteligência Artificial, com o objetivo de implementar e compreender algoritmos de tokenização baseados em sub-palavras.

O trabalho é dividido em duas abordagens principais:

- Implementação manual do algoritmo Byte Pair Encoding (BPE)
- Utilização do tokenizador WordPiece através da biblioteca Hugging Face

---

## Objetivos

- Compreender como modelos de linguagem processam texto
- Implementar o cálculo de frequências de pares de símbolos
- Simular o processo de fusão do BPE
- Explorar tokenização real utilizada em modelos como BERT
- Entender como sub-palavras evitam problemas de vocabulário desconhecido

---

## Estrutura do Projeto

```
lab6/
├── main.py                 # Execução principal
├── bpe.py                  # Implementação do BPE
├── wordpiece.py       # Demonstração do WordPiece
├── requirements.txt        # Dependências
└── README.md               # Documentação
```

---

## Como Executar

### 1. Criar ambiente virtual

```bash
python -m venv venv
```

### 2. Ativar ambiente

#### Linux / Ubuntu / macOS
```bash
source venv/bin/activate
```

#### Windows
```bash
venv\Scripts\activate
```

### 3. Instalar dependências

```bash
pip install -r requirements.txt
```

### 4. Executar o projeto

```bash
python main.py
```

---

## Tarefa 1 — Motor de Frequências

Foi implementada a função:

```python
get_stats(vocab)
```

Responsável por:

- Percorrer o vocabulário
- Identificar pares adjacentes
- Contar suas frequências

### Validação

O par ('e', 's') retorna frequência 9, conforme esperado.

---

## Tarefa 2 — Loop de Fusão (BPE)

Foi implementado:

```python
merge_vocab(pair, vocab)
train_bpe(vocab, num_merges=5)
```

O processo executa:

1. Identificação do par mais frequente
2. Fusão do par
3. Atualização do vocabulário
4. Repetição por 5 iterações

### Resultado esperado

Formação de tokens como:

```
est</w>
```

ou variações equivalentes dependendo da ordem das fusões.

---

## Tarefa 3 — WordPiece (Hugging Face)

Foi utilizado:

```python
from transformers import AutoTokenizer
```

Modelo:

```
bert-base-multilingual-cased
```

### Frase utilizada

```
"Os hiper-parâmetros do transformer são inconstitucionalmente difíceis de ajustar."
```

---

## Explicação dos Tokens "##"

No WordPiece:

- Tokens com "##" representam continuação de uma palavra
- Exemplo:
  ```
  ["inconstitucional", "##mente"]
  ```

Isso significa que:

```
inconstitucionalmente = inconstitucional + mente
```

### Importância

Essa abordagem evita que o modelo falhe ao encontrar palavras desconhecidas.

Ao invés de depender de palavras completas, ele utiliza sub-partes conhecidas.

Isso garante:

- maior generalização
- menor tamanho de vocabulário
- melhor desempenho em textos reais

---

## Otimizações Aplicadas

O código foi otimizado para execução em CPU:

- Remoção de uso de regex no merge
- Uso de listas ao invés de manipulação de strings pesadas
- Cache do tokenizer Hugging Face
- Estruturas simples e eficientes
- Sem uso de GPU ou bibliotecas desnecessárias

---

## Uso de Inteligência Artificial

Este projeto contou com o auxílio de IA generativa nas seguintes partes:

### Trechos assistidos por IA

- Estrutura modular do projeto
- Implementação da função merge_vocab
- Otimização do código para CPU
- Organização do README

### Revisão humana

Todos os trechos foram:

- analisados
- testados
- adaptados conforme o enunciado

### Conformidade acadêmica

O uso de IA foi limitado a:

- apoio na construção do código
- explicação de conceitos

Sem substituição do entendimento do aluno.

---

## Conclusão

Este laboratório permitiu compreender na prática como funciona a tokenização moderna utilizada em modelos de linguagem.

A implementação do BPE evidenciou:

- como padrões frequentes são aprendidos
- como palavras são quebradas em partes menores

Já o WordPiece demonstrou:

- aplicação real em modelos de NLP
- eficiência no tratamento de vocabulário desconhecido

---

## Versão

v1.0
