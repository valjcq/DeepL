import sentencepiece as spm

FILE_PATH_ENG = '5_POST/data/english.txt'
FILE_PATH_FRA = '5_POST/data/french.txt'

spm.SentencePieceTrainer.train(
    input=FILE_PATH_ENG,
    model_prefix='5_POST/data/spm_eng',
    vocab_size=1000, user_defined_symbols=["<pad>"]
)

spm.SentencePieceTrainer.train(
    input=FILE_PATH_FRA,
    model_prefix='5_POST/data/spm_fra',
    vocab_size=1000, user_defined_symbols=["<pad>"]
)