from transformers import AutoTokenizer


TEST_SENTENCE = "Os hiper-parâmetros do transformer são inconstitucionalmente difíceis de ajustar."

_TOKENIZER = None


def load_tokenizer():
    """
    Carrega o tokenizador apenas uma vez.

    Otimização:
    - cache em variável global
    - evita recarregar modelo em CPU
    """
    global _TOKENIZER

    if _TOKENIZER is None:
        _TOKENIZER = AutoTokenizer.from_pretrained(
            "bert-base-multilingual-cased",
            use_fast=True
        )

    return _TOKENIZER


def tokenize_test_sentence():
    """
    Tokeniza a frase do enunciado.
    """
    tokenizer = load_tokenizer()
    return tokenizer.tokenize(TEST_SENTENCE)


def print_wordpiece_result():
    """
    Imprime os tokens no terminal.
    """
    tokens = tokenize_test_sentence()

    print("\n=== Tarefa 3: WordPiece com Hugging Face ===")
    print(f'Frase: "{TEST_SENTENCE}"')
    print("Tokens gerados:")
    print(tokens)