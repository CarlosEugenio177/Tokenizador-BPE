from bpe import (
    get_initial_vocab,
    get_stats,
    train_bpe,
    validate_task_1,
    contains_est_token,
)
from wordpiece import print_wordpiece_result


def print_vocab(vocab, title):
    print(title)
    for word, freq in vocab.items():
        print(f"  {word}: {freq}")


def print_stats(stats, title):
    print(title)
    for pair, freq in sorted(stats.items(), key=lambda x: (-x[1], x[0])):
        print(f"  {pair}: {freq}")


def run_task_1():
    print("=== Tarefa 1: Motor de Frequências ===")
    vocab = get_initial_vocab()

    print_vocab(vocab, "Vocabulário inicial:")

    stats = get_stats(vocab)
    print_stats(stats, "\nFrequência dos pares adjacentes:")

    es_count = validate_task_1(vocab)
    print(f"\nValidação: frequência de ('e', 's') = {es_count}")

    if es_count == 9:
        print("Validação OK: o par ('e', 's') tem frequência máxima 9.")
    else:
        print("Validação FALHOU: o valor esperado era 9.")

    return vocab


def run_task_2(vocab):
    print("\n=== Tarefa 2: Loop de Fusão ===")
    final_vocab, merges_done = train_bpe(vocab, num_merges=5, verbose=True)

    print("\nResumo das fusões realizadas:")
    for i, pair in enumerate(merges_done, start=1):
        print(f"  {i}. {pair}")

    print_vocab(final_vocab, "\nVocabulário final:")

    if contains_est_token(final_vocab):
        print("\nValidação observacional: houve formação de token como 'est</w>' ou equivalente.")
    else:
        print("\nObservação: a ordem dos merges pode mudar a forma exata visível do token final.")

    return final_vocab


def run_task_3():
    print_wordpiece_result()


def main():
    vocab = run_task_1()
    run_task_2(vocab)
    run_task_3()


if __name__ == "__main__":
    main()