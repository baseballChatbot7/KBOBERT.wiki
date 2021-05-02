# Hyperparameter

```
    wp_tokenizer = BertWordPieceTokenizer(
        clean_text=True,
        handle_chinese_chars=True,
        strip_accents=False,
        lowercase=False,
        )

    wp_tokenizer.train(
        files='/opt/ml/code/KBOBERT/KBOBERT Data.txt',
        vocab_size=32000,
        min_frequency=2,
        show_progress=True,
        special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"],
        wordpieces_prefix="##"
        )

    wp_tokenizer.save_model('./')

    tokenizer = BertTokenizerFast(
        vocab_file="/opt/ml/code/KBOBERT/vocab.txt",
        max_len=512,
        do_lower_case=False,
        )

    tokenizer.add_special_tokens({'mask_token':'[MASK]'})

    # https://huggingface.co/transformers/model_doc/bert.html#bertconfig

    config = BertConfig(
        vocab_size=32000,
        hidden_size=256,
        num_hidden_layers=6,
        num_attention_heads=4,
        intermediate_size=3072,
        hidden_act="gelu",
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
        max_position_embeddings=512,
        type_vocab_size=2,
        pad_token_id=0,
        position_embedding_type="absolute"
    )

    model = BertForPreTraining(config=config)
    model.num_parameters()

    train_dataset = TextDatasetForNextSentencePrediction(
        tokenizer=tokenizer,
        file_path='/opt/ml/code/KBOBERT/KBOBERT Data.txt',
        block_size=512,
        overwrite_cache=False,
        short_seq_probability=0.1,
        nsp_probability=0.5,
        )

    eval_dataset = TextDatasetForNextSentencePrediction(
        tokenizer=tokenizer,
        file_path='/opt/ml/code/KBOBERT/wiki_20190620_small.txt',
        block_size=512,
        overwrite_cache=False,
        short_seq_probability=0.1,
        nsp_probability=0.5,
        )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=True, mlm_probability=0.15
        )

    training_args = TrainingArguments(
        output_dir='./model_output',
        overwrite_output_dir=True,
        num_train_epochs=16,
        learning_rate=5e-5,
        per_device_train_batch_size=64,
        per_device_eval_batch_size=64,
        evaluation_strategy='steps',
        eval_steps=10000,
        warmup_steps=10000,
        weight_decay=0.01,
        dataloader_num_workers=4,
        fp16=True,
        save_steps=10000,
        save_total_limit=3,
        )

    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset
        )

    trainer.train()

    trainer.save_model('./')
```

# Result

```print('1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 태그 아웃됐다.')```

```
print(nlp_fill('1회 선두타자가 중전 [MASK] 출루했으나 1사 후 2루 도루를 시도했다가 태그 아웃됐다.'))

[{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.041217587888240814, 'token': 3181, 'token_str': '안타로'},
{'sequence': '[CLS] 1회 선두타자가 중전 땅볼로 출루했으나 1사 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.03706974536180496, 'token': 5383, 'token_str': '땅볼로'},
{'sequence': '[CLS] 1회 선두타자가 중전 1점을 출루했으나 1사 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.03673345223069191, 'token': 3629, 'token_str': '1점을'},
{'sequence': '[CLS] 1회 선두타자가 중전 연속 출루했으나 1사 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.030651027336716652, 'token': 2329, 'token_str': '연속'},
{'sequence': '[CLS] 1회 선두타자가 중전 적시타로 출루했으나 1사 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.028649872168898582, 'token': 3264, 'token_str': '적시타로'}]
```

```
print(nlp_fill('1회 선두타자가 중전 안타로 [MASK] 1사 후 2루 도루를 시도했다가 태그 아웃됐다.'))

[{'sequence': '[CLS] 1회 선두타자가 중전 안타로 만든 1사 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.06549528986215591, 'token': 2546, 'token_str': '만든'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 후 1사 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.042389050126075745, 'token': 986, 'token_str': '후'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 1사 1사 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.038299623876810074, 'token': 2340, 'token_str': '1사'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로, 1사 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.03374294191598892, 'token': 13, 'token_str': ','},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 만루 1사 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.030802858993411064, 'token': 2749, 'token_str': '만루'}]
```

```
print(nlp_fill('1회 선두타자가 중전 안타로 출루했으나 [MASK] 후 2루 도루를 시도했다가 태그 아웃됐다.'))

[{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나, 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.25725486874580383, 'token': 13, 'token_str': ','},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.12276484072208405, 'token': 2340, 'token_str': '1사'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 2사 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.07861363887786865, 'token': 2498, 'token_str': '2사'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 득점 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.01726805418729782, 'token': 2797, 'token_str': '득점'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 출루 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.013586567714810371, 'token': 3259, 'token_str': '출루'}]
```

```
print(nlp_fill('1회 선두타자가 중전 안타로 출루했으나 1사 후 [MASK] 도루를 시도했다가 태그 아웃됐다.'))

[{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 1사 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.05010730400681496, 'token': 2340, 'token_str': '1사'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 연속 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.03792038559913635, 'token': 2329, 'token_str': '연속'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2사 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.03295544907450676, 'token': 2498, 'token_str': '2사'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.02953876368701458, 'token': 2128, 'token_str': '2루'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후, 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.02430436760187149, 'token': 13, 'token_str': ','}]
```

```
print(nlp_fill('1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 [MASK] 시도했다가 태그 아웃됐다.'))

[{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 찬스를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.14018428325653076, 'token': 3632, 'token_str': '찬스를'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 기회를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.08533500134944916, 'token': 2870, 'token_str': '기회를'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 2루 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.05981355533003807, 'token': 2128, 'token_str': '2루'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 땅볼로 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.04033666476607323, 'token': 5383, 'token_str': '땅볼로'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 볼넷으로 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.027929602190852165, 'token': 3581, 'token_str': '볼넷으로'}]
```

```
print(nlp_fill('1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 [MASK] 아웃됐다.'))

[{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 기회를 아웃됐다. [SEP]', 'score': 0.053264010697603226, 'token': 2870, 'token_str': '기회를'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 볼넷을 아웃됐다. [SEP]', 'score': 0.03372560441493988, 'token': 4372, 'token_str': '볼넷을'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 2루 아웃됐다. [SEP]', 'score': 0.03131946548819542, 'token': 2128, 'token_str': '2루'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 찬스를 아웃됐다. [SEP]', 'score': 0.02172514609992504, 'token': 3632, 'token_str': '찬스를'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 볼넷으로 아웃됐다. [SEP]', 'score': 0.016879284754395485, 'token': 3581, 'token_str': '볼넷으로'}]
```

```
print(nlp_fill('1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 태그 [MASK] 됐다.'))

[{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 태그하게 됐다. [SEP]', 'score': 0.09750877320766449, 'token': 2003, 'token_str': '##하게'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 태그를 됐다. [SEP]', 'score': 0.07154429703950882, 'token': 1076, 'token_str': '##를'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 태그이 됐다. [SEP]', 'score': 0.0403871163725853, 'token': 1009, 'token_str': '##이'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 태그가 됐다. [SEP]', 'score': 0.04025230184197426, 'token': 1023, 'token_str': '##가'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 태그을 됐다. [SEP]', 'score': 0.03568030521273613, 'token': 1077, 'token_str': '##을'}]
```
