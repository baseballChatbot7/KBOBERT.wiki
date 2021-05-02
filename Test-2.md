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

# Record

{'loss': 11.0054, 'learning_rate': 2.5e-06, 'epoch': 0.06}
{'loss': 10.6763, 'learning_rate': 5e-06, 'epoch': 0.12}
{'loss': 10.3356, 'learning_rate': 7.5e-06, 'epoch': 0.18}
{'loss': 9.9346, 'learning_rate': 1e-05, 'epoch': 0.23}
{'loss': 9.5743, 'learning_rate': 1.25e-05, 'epoch': 0.29}
{'loss': 9.3947, 'learning_rate': 1.5e-05, 'epoch': 0.35}
{'loss': 9.3181, 'learning_rate': 1.75e-05, 'epoch': 0.41}
{'loss': 9.2579, 'learning_rate': 2e-05, 'epoch': 0.47}
{'loss': 9.2148, 'learning_rate': 2.25e-05, 'epoch': 0.53}
{'loss': 9.1722, 'learning_rate': 2.5e-05, 'epoch': 0.59}
{'loss': 9.1154, 'learning_rate': 2.7500000000000004e-05, 'epoch': 0.64}
{'loss': 9.0545, 'learning_rate': 3e-05, 'epoch': 0.7}
{'loss': 8.9792, 'learning_rate': 3.2500000000000004e-05, 'epoch': 0.76}
{'loss': 8.8741, 'learning_rate': 3.5e-05, 'epoch': 0.82}
{'loss': 8.791, 'learning_rate': 3.7500000000000003e-05, 'epoch': 0.88}
{'loss': 8.7468, 'learning_rate': 4e-05, 'epoch': 0.94}
{'loss': 8.7056, 'learning_rate': 4.25e-05, 'epoch': 1.0}
  6%|██▏                               | 8542/136672 [51:16<13:26:51,  2.65it/s]huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
{'loss': 8.6633, 'learning_rate': 4.5e-05, 'epoch': 1.05}
{'loss': 8.6342, 'learning_rate': 4.75e-05, 'epoch': 1.11}
{'loss': 8.5981, 'learning_rate': 5e-05, 'epoch': 1.17}
  7%|██▎                            | 10000/136672 [1:00:05<12:46:11,  2.76it/s]huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)

  0%|                                                    | 0/13 [00:00<?, ?it/s]
 15%|██████▊                                     | 2/13 [00:00<00:00, 12.34it/s]
 23%|██████████▏                                 | 3/13 [00:00<00:01,  9.10it/s]
 31%|█████████████▌                              | 4/13 [00:00<00:01,  7.71it/s]
 38%|████████████████▉                           | 5/13 [00:00<00:01,  6.99it/s]
 46%|████████████████████▎                       | 6/13 [00:00<00:01,  6.54it/s]
 54%|███████████████████████▋                    | 7/13 [00:01<00:00,  6.23it/s]
 62%|███████████████████████████                 | 8/13 [00:01<00:00,  6.05it/s]
 69%|██████████████████████████████▍             | 9/13 [00:01<00:00,  5.94it/s]
 77%|█████████████████████████████████          | 10/13 [00:01<00:00,  5.84it/s]
 85%|████████████████████████████████████▍      | 11/13 [00:01<00:00,  5.80it/s]
 92%|███████████████████████████████████████▋   | 12/13 [00:01<00:00,  5.76it/s]
                                                                                
{'eval_loss': 8.723390579223633, 'eval_runtime': 3.0057, 'eval_samples_per_second': 255.844, 'epoch': 1.17}
  7%|██▎                            | 10000/136672 [1:00:08<12:46:11,  2.76it/s]
100%|███████████████████████████████████████████| 13/13 [00:02<00:00,  5.64it/s]
{'loss': 8.563, 'learning_rate': 4.9802639888846786e-05, 'epoch': 1.23}
{'loss': 8.5252, 'learning_rate': 4.960527977769358e-05, 'epoch': 1.29}
{'loss': 8.49, 'learning_rate': 4.940791966654036e-05, 'epoch': 1.35}
{'loss': 8.4547, 'learning_rate': 4.9210559555387144e-05, 'epoch': 1.4}
{'loss': 8.4296, 'learning_rate': 4.9013199444233935e-05, 'epoch': 1.46}
{'loss': 8.3941, 'learning_rate': 4.881583933308071e-05, 'epoch': 1.52}
{'loss': 8.3623, 'learning_rate': 4.8618479221927496e-05, 'epoch': 1.58}
{'loss': 8.3286, 'learning_rate': 4.8421119110774286e-05, 'epoch': 1.64}
{'loss': 8.2845, 'learning_rate': 4.822375899962107e-05, 'epoch': 1.7}
{'loss': 8.2484, 'learning_rate': 4.8026398888467854e-05, 'epoch': 1.76}
{'loss': 8.1999, 'learning_rate': 4.7829038777314644e-05, 'epoch': 1.81}
{'loss': 8.1608, 'learning_rate': 4.763167866616143e-05, 'epoch': 1.87}
{'loss': 8.1279, 'learning_rate': 4.743431855500821e-05, 'epoch': 1.93}
{'loss': 8.0878, 'learning_rate': 4.7236958443855e-05, 'epoch': 1.99}
 12%|███▉                           | 17084/136672 [1:42:45<12:29:14,  2.66it/s]huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
{'loss': 8.0483, 'learning_rate': 4.7039598332701786e-05, 'epoch': 2.05}
{'loss': 8.011, 'learning_rate': 4.684223822154857e-05, 'epoch': 2.11}
{'loss': 7.9908, 'learning_rate': 4.6644878110395353e-05, 'epoch': 2.17}
{'loss': 7.9658, 'learning_rate': 4.644751799924214e-05, 'epoch': 2.22}
{'loss': 7.9463, 'learning_rate': 4.625015788808892e-05, 'epoch': 2.28}
{'loss': 7.9253, 'learning_rate': 4.6052797776935705e-05, 'epoch': 2.34}
 15%|████▌                          | 20000/136672 [2:00:19<11:45:05,  2.76it/s]huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)

  0%|                                                    | 0/13 [00:00<?, ?it/s]
 15%|██████▊                                     | 2/13 [00:00<00:00, 12.07it/s]
 23%|██████████▏                                 | 3/13 [00:00<00:01,  9.07it/s]
 31%|█████████████▌                              | 4/13 [00:00<00:01,  7.70it/s]
 38%|████████████████▉                           | 5/13 [00:00<00:01,  6.96it/s]
 46%|████████████████████▎                       | 6/13 [00:00<00:01,  6.52it/s]
 54%|███████████████████████▋                    | 7/13 [00:01<00:00,  6.23it/s]
 62%|███████████████████████████                 | 8/13 [00:01<00:00,  6.06it/s]
 69%|██████████████████████████████▍             | 9/13 [00:01<00:00,  5.94it/s]
 77%|█████████████████████████████████          | 10/13 [00:01<00:00,  5.84it/s]
 85%|████████████████████████████████████▍      | 11/13 [00:01<00:00,  5.80it/s]
 92%|███████████████████████████████████████▋   | 12/13 [00:01<00:00,  5.75it/s]
                                                                                
{'eval_loss': 8.056386947631836, 'eval_runtime': 2.9947, 'eval_samples_per_second': 256.787, 'epoch': 2.34}
 15%|████▌                          | 20000/136672 [2:00:22<11:45:05,  2.76it/s]
100%|███████████████████████████████████████████| 13/13 [00:02<00:00,  5.71it/s]
{'loss': 7.8934, 'learning_rate': 4.5855437665782495e-05, 'epoch': 2.4}
{'loss': 7.8764, 'learning_rate': 4.565807755462928e-05, 'epoch': 2.46}
{'loss': 7.859, 'learning_rate': 4.546071744347606e-05, 'epoch': 2.52}
{'loss': 7.8364, 'learning_rate': 4.526335733232285e-05, 'epoch': 2.58}
{'loss': 7.8076, 'learning_rate': 4.506599722116964e-05, 'epoch': 2.63}
{'loss': 7.7983, 'learning_rate': 4.486863711001642e-05, 'epoch': 2.69}
{'loss': 7.7711, 'learning_rate': 4.467127699886321e-05, 'epoch': 2.75}
{'loss': 7.7573, 'learning_rate': 4.4473916887709995e-05, 'epoch': 2.81}
{'loss': 7.7387, 'learning_rate': 4.427655677655678e-05, 'epoch': 2.87}
{'loss': 7.7301, 'learning_rate': 4.407919666540356e-05, 'epoch': 2.93}
{'loss': 7.7129, 'learning_rate': 4.3881836554250346e-05, 'epoch': 2.99}
 19%|█████▊                         | 25626/136672 [2:34:12<11:36:00,  2.66it/s]huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
{'loss': 7.6806, 'learning_rate': 4.368447644309713e-05, 'epoch': 3.04}
{'loss': 7.6692, 'learning_rate': 4.348711633194392e-05, 'epoch': 3.1}
{'loss': 7.6577, 'learning_rate': 4.3289756220790705e-05, 'epoch': 3.16}
{'loss': 7.6383, 'learning_rate': 4.309239610963749e-05, 'epoch': 3.22}
{'loss': 7.6375, 'learning_rate': 4.289503599848428e-05, 'epoch': 3.28}
{'loss': 7.6239, 'learning_rate': 4.269767588733106e-05, 'epoch': 3.34}
{'loss': 7.6145, 'learning_rate': 4.2500315776177846e-05, 'epoch': 3.39}
{'loss': 7.6077, 'learning_rate': 4.230295566502464e-05, 'epoch': 3.45}
{'loss': 7.5934, 'learning_rate': 4.210559555387142e-05, 'epoch': 3.51}
 22%|██████▊                        | 30000/136672 [3:00:32<10:38:52,  2.78it/s]huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)

  0%|                                                    | 0/13 [00:00<?, ?it/s]
 15%|██████▊                                     | 2/13 [00:00<00:00, 13.04it/s]
 23%|██████████▏                                 | 3/13 [00:00<00:01,  9.39it/s]
 31%|█████████████▌                              | 4/13 [00:00<00:01,  7.84it/s]
 38%|████████████████▉                           | 5/13 [00:00<00:01,  7.04it/s]
 46%|████████████████████▎                       | 6/13 [00:00<00:01,  6.57it/s]
 54%|███████████████████████▋                    | 7/13 [00:01<00:00,  6.29it/s]
 62%|███████████████████████████                 | 8/13 [00:01<00:00,  6.09it/s]
 69%|██████████████████████████████▍             | 9/13 [00:01<00:00,  5.96it/s]
 77%|█████████████████████████████████          | 10/13 [00:01<00:00,  5.87it/s]
 85%|████████████████████████████████████▍      | 11/13 [00:01<00:00,  5.82it/s]
 92%|███████████████████████████████████████▋   | 12/13 [00:01<00:00,  5.77it/s]
                                                                                
{'eval_loss': 7.690319061279297, 'eval_runtime': 3.0119, 'eval_samples_per_second': 255.317, 'epoch': 3.51}
 22%|██████▊                        | 30000/136672 [3:00:35<10:38:52,  2.78it/s]
100%|███████████████████████████████████████████| 13/13 [00:02<00:00,  5.75it/s]
{'loss': 7.5981, 'learning_rate': 4.1908235442718204e-05, 'epoch': 3.57}
{'loss': 7.5937, 'learning_rate': 4.171087533156499e-05, 'epoch': 3.63}
{'loss': 7.5887, 'learning_rate': 4.151351522041177e-05, 'epoch': 3.69}
{'loss': 7.5639, 'learning_rate': 4.1316155109258556e-05, 'epoch': 3.75}
{'loss': 7.5597, 'learning_rate': 4.111879499810534e-05, 'epoch': 3.8}
{'loss': 7.5522, 'learning_rate': 4.092143488695213e-05, 'epoch': 3.86}
{'loss': 7.5512, 'learning_rate': 4.0724074775798914e-05, 'epoch': 3.92}
{'loss': 7.5338, 'learning_rate': 4.05267146646457e-05, 'epoch': 3.98}
 25%|███████▊                       | 34168/136672 [3:25:39<10:43:01,  2.66it/s]huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
{'loss': 7.5052, 'learning_rate': 4.032935455349249e-05, 'epoch': 4.04}
{'loss': 7.4901, 'learning_rate': 4.013199444233927e-05, 'epoch': 4.1}
{'loss': 7.4899, 'learning_rate': 3.9934634331186056e-05, 'epoch': 4.16}
{'loss': 7.483, 'learning_rate': 3.9737274220032846e-05, 'epoch': 4.21}
{'loss': 7.4768, 'learning_rate': 3.953991410887963e-05, 'epoch': 4.27}
{'loss': 7.4676, 'learning_rate': 3.9342553997726414e-05, 'epoch': 4.33}
{'loss': 7.4675, 'learning_rate': 3.91451938865732e-05, 'epoch': 4.39}
{'loss': 7.4647, 'learning_rate': 3.894783377541998e-05, 'epoch': 4.45}
{'loss': 7.4619, 'learning_rate': 3.8750473664266765e-05, 'epoch': 4.51}
{'loss': 7.4451, 'learning_rate': 3.8553113553113556e-05, 'epoch': 4.57}
{'loss': 7.447, 'learning_rate': 3.835575344196034e-05, 'epoch': 4.62}
{'loss': 7.4304, 'learning_rate': 3.815839333080712e-05, 'epoch': 4.68}
 29%|█████████▎                      | 40000/136672 [4:00:47<9:44:33,  2.76it/s]huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)

  0%|                                                    | 0/13 [00:00<?, ?it/s]
 15%|██████▊                                     | 2/13 [00:00<00:00, 11.80it/s]
 23%|██████████▏                                 | 3/13 [00:00<00:01,  8.98it/s]
 31%|█████████████▌                              | 4/13 [00:00<00:01,  7.65it/s]
 38%|████████████████▉                           | 5/13 [00:00<00:01,  6.92it/s]
 46%|████████████████████▎                       | 6/13 [00:00<00:01,  6.51it/s]
 54%|███████████████████████▋                    | 7/13 [00:01<00:00,  6.22it/s]
 62%|███████████████████████████                 | 8/13 [00:01<00:00,  6.05it/s]
 69%|██████████████████████████████▍             | 9/13 [00:01<00:00,  5.92it/s]
 77%|█████████████████████████████████          | 10/13 [00:01<00:00,  5.87it/s]
 85%|████████████████████████████████████▍      | 11/13 [00:01<00:00,  5.77it/s]
 92%|███████████████████████████████████████▋   | 12/13 [00:01<00:00,  5.75it/s]
                                                                                
{'eval_loss': 7.4997968673706055, 'eval_runtime': 2.9838, 'eval_samples_per_second': 257.725, 'epoch': 4.68}
 29%|█████████▎                      | 40000/136672 [4:00:50<9:44:33,  2.76it/s]
100%|███████████████████████████████████████████| 13/13 [00:02<00:00,  5.71it/s]
{'loss': 7.4315, 'learning_rate': 3.7961033219653914e-05, 'epoch': 4.74}
{'loss': 7.4235, 'learning_rate': 3.77636731085007e-05, 'epoch': 4.8}
{'loss': 7.4191, 'learning_rate': 3.756631299734748e-05, 'epoch': 4.86}
{'loss': 7.414, 'learning_rate': 3.736895288619427e-05, 'epoch': 4.92}
{'loss': 7.4115, 'learning_rate': 3.7171592775041055e-05, 'epoch': 4.98}
 31%|█████████▋                     | 42710/136672 [4:17:11<10:32:27,  2.48it/s]huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
{'loss': 7.3945, 'learning_rate': 3.697423266388784e-05, 'epoch': 5.03}
{'loss': 7.3709, 'learning_rate': 3.677687255273462e-05, 'epoch': 5.09}
{'loss': 7.3591, 'learning_rate': 3.657951244158141e-05, 'epoch': 5.15}
{'loss': 7.3642, 'learning_rate': 3.638215233042819e-05, 'epoch': 5.21}
{'loss': 7.3595, 'learning_rate': 3.618479221927498e-05, 'epoch': 5.27}
{'loss': 7.3536, 'learning_rate': 3.5987432108121765e-05, 'epoch': 5.33}
{'loss': 7.3488, 'learning_rate': 3.579007199696855e-05, 'epoch': 5.39}
{'loss': 7.3436, 'learning_rate': 3.559271188581534e-05, 'epoch': 5.44}
{'loss': 7.3436, 'learning_rate': 3.539535177466212e-05, 'epoch': 5.5}
{'loss': 7.3359, 'learning_rate': 3.5197991663508907e-05, 'epoch': 5.56}
{'loss': 7.3326, 'learning_rate': 3.500063155235569e-05, 'epoch': 5.62}
{'loss': 7.325, 'learning_rate': 3.480327144120248e-05, 'epoch': 5.68}
{'loss': 7.3217, 'learning_rate': 3.4605911330049265e-05, 'epoch': 5.74}
{'loss': 7.3137, 'learning_rate': 3.440855121889605e-05, 'epoch': 5.79}
{'loss': 7.3171, 'learning_rate': 3.421119110774283e-05, 'epoch': 5.85}
 37%|███████████▋                    | 50000/136672 [5:01:03<8:42:12,  2.77it/s]huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)

  0%|                                                    | 0/13 [00:00<?, ?it/s]
 15%|██████▊                                     | 2/13 [00:00<00:00, 11.38it/s]
 23%|██████████▏                                 | 3/13 [00:00<00:01,  8.77it/s]
 31%|█████████████▌                              | 4/13 [00:00<00:01,  7.53it/s]
 38%|████████████████▉                           | 5/13 [00:00<00:01,  6.87it/s]
 46%|████████████████████▎                       | 6/13 [00:00<00:01,  6.46it/s]
 54%|███████████████████████▋                    | 7/13 [00:01<00:00,  6.20it/s]
 62%|███████████████████████████                 | 8/13 [00:01<00:00,  6.03it/s]
 69%|██████████████████████████████▍             | 9/13 [00:01<00:00,  5.93it/s]
 77%|█████████████████████████████████          | 10/13 [00:01<00:00,  5.85it/s]
 85%|████████████████████████████████████▍      | 11/13 [00:01<00:00,  5.80it/s]
 92%|███████████████████████████████████████▋   | 12/13 [00:01<00:00,  5.76it/s]
                                                                                
{'eval_loss': 7.4968085289001465, 'eval_runtime': 2.9755, 'eval_samples_per_second': 258.444, 'epoch': 5.85}
 37%|███████████▋                    | 50000/136672 [5:01:06<8:42:12,  2.77it/s]
100%|███████████████████████████████████████████| 13/13 [00:02<00:00,  5.70it/s]
{'loss': 7.3005, 'learning_rate': 3.4013830996589616e-05, 'epoch': 5.91}
{'loss': 7.2969, 'learning_rate': 3.38164708854364e-05, 'epoch': 5.97}
 38%|████████████                    | 51252/136672 [5:08:38<8:56:06,  2.66it/s]huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
{'loss': 7.2937, 'learning_rate': 3.361911077428319e-05, 'epoch': 6.03}
{'loss': 7.269, 'learning_rate': 3.3421750663129974e-05, 'epoch': 6.09}
{'loss': 7.2676, 'learning_rate': 3.322439055197676e-05, 'epoch': 6.15}
{'loss': 7.2613, 'learning_rate': 3.302703044082355e-05, 'epoch': 6.2}
{'loss': 7.256, 'learning_rate': 3.282967032967033e-05, 'epoch': 6.26}
{'loss': 7.2526, 'learning_rate': 3.2632310218517116e-05, 'epoch': 6.32}
{'loss': 7.2492, 'learning_rate': 3.2434950107363906e-05, 'epoch': 6.38}
{'loss': 7.2438, 'learning_rate': 3.223758999621069e-05, 'epoch': 6.44}
{'loss': 7.251, 'learning_rate': 3.2040229885057474e-05, 'epoch': 6.5}
{'loss': 7.2431, 'learning_rate': 3.184286977390426e-05, 'epoch': 6.56}
{'loss': 7.2399, 'learning_rate': 3.164550966275104e-05, 'epoch': 6.61}
{'loss': 7.2331, 'learning_rate': 3.1448149551597825e-05, 'epoch': 6.67}
{'loss': 7.2293, 'learning_rate': 3.1250789440444616e-05, 'epoch': 6.73}
{'loss': 7.2247, 'learning_rate': 3.10534293292914e-05, 'epoch': 6.79}
{'loss': 7.2218, 'learning_rate': 3.085606921813818e-05, 'epoch': 6.85}
{'loss': 7.2187, 'learning_rate': 3.0658709106984974e-05, 'epoch': 6.91}
{'loss': 7.2168, 'learning_rate': 3.0461348995831758e-05, 'epoch': 6.97}
 44%|██████████████                  | 59794/136672 [6:00:07<7:54:48,  2.70it/s]huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
{'loss': 7.2039, 'learning_rate': 3.026398888467854e-05, 'epoch': 7.02}
 44%|██████████████                  | 60000/136672 [6:01:23<7:41:39,  2.77it/s]huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)

  0%|                                                    | 0/13 [00:00<?, ?it/s]
 15%|██████▊                                     | 2/13 [00:00<00:00, 13.21it/s]
 23%|██████████▏                                 | 3/13 [00:00<00:01,  9.45it/s]
 31%|█████████████▌                              | 4/13 [00:00<00:01,  7.89it/s]
 38%|████████████████▉                           | 5/13 [00:00<00:01,  7.03it/s]
 46%|████████████████████▎                       | 6/13 [00:00<00:01,  6.58it/s]
 54%|███████████████████████▋                    | 7/13 [00:01<00:00,  6.29it/s]
 62%|███████████████████████████                 | 8/13 [00:01<00:00,  6.10it/s]
 69%|██████████████████████████████▍             | 9/13 [00:01<00:00,  5.96it/s]
 77%|█████████████████████████████████          | 10/13 [00:01<00:00,  5.87it/s]
 85%|████████████████████████████████████▍      | 11/13 [00:01<00:00,  5.81it/s]
 92%|███████████████████████████████████████▋   | 12/13 [00:01<00:00,  5.78it/s]
                                                                                
{'eval_loss': 7.349855899810791, 'eval_runtime': 2.9812, 'eval_samples_per_second': 257.95, 'epoch': 7.02}
 44%|██████████████                  | 60000/136672 [6:01:25<7:41:39,  2.77it/s]
100%|███████████████████████████████████████████| 13/13 [00:02<00:00,  5.72it/s]
{'loss': 7.1899, 'learning_rate': 3.006662877352533e-05, 'epoch': 7.08}
{'loss': 7.1742, 'learning_rate': 2.9869268662372112e-05, 'epoch': 7.14}
{'loss': 7.1758, 'learning_rate': 2.9671908551218896e-05, 'epoch': 7.2}
{'loss': 7.1748, 'learning_rate': 2.947454844006568e-05, 'epoch': 7.26}
{'loss': 7.1721, 'learning_rate': 2.927718832891247e-05, 'epoch': 7.32}
{'loss': 7.1602, 'learning_rate': 2.9079828217759254e-05, 'epoch': 7.38}
{'loss': 7.1666, 'learning_rate': 2.8882468106606038e-05, 'epoch': 7.43}
{'loss': 7.1549, 'learning_rate': 2.8685107995452825e-05, 'epoch': 7.49}
{'loss': 7.1583, 'learning_rate': 2.848774788429961e-05, 'epoch': 7.55}
{'loss': 7.1534, 'learning_rate': 2.8290387773146393e-05, 'epoch': 7.61}
{'loss': 7.149, 'learning_rate': 2.8093027661993183e-05, 'epoch': 7.67}
{'loss': 7.1425, 'learning_rate': 2.7895667550839967e-05, 'epoch': 7.73}
{'loss': 7.1456, 'learning_rate': 2.769830743968675e-05, 'epoch': 7.79}
{'loss': 7.1407, 'learning_rate': 2.7500947328533538e-05, 'epoch': 7.84}
{'loss': 7.1282, 'learning_rate': 2.730358721738032e-05, 'epoch': 7.9}
{'loss': 7.1244, 'learning_rate': 2.7106227106227105e-05, 'epoch': 7.96}
 50%|████████████████                | 68336/136672 [6:51:34<7:10:34,  2.65it/s]huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
{'loss': 7.1098, 'learning_rate': 2.6908866995073896e-05, 'epoch': 8.02}
{'loss': 7.0873, 'learning_rate': 2.671150688392068e-05, 'epoch': 8.08}
{'loss': 7.0897, 'learning_rate': 2.6514146772767463e-05, 'epoch': 8.14}
{'loss': 7.0836, 'learning_rate': 2.631678666161425e-05, 'epoch': 8.19}
 51%|████████████████▍               | 70000/136672 [7:01:36<6:34:17,  2.82it/s]huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)

  0%|                                                    | 0/13 [00:00<?, ?it/s]
 15%|██████▊                                     | 2/13 [00:00<00:00, 13.79it/s]
 23%|██████████▏                                 | 3/13 [00:00<00:01,  9.66it/s]
 31%|█████████████▌                              | 4/13 [00:00<00:01,  7.98it/s]
 38%|████████████████▉                           | 5/13 [00:00<00:01,  7.13it/s]
 46%|████████████████████▎                       | 6/13 [00:00<00:01,  6.62it/s]
 54%|███████████████████████▋                    | 7/13 [00:01<00:00,  6.33it/s]
 62%|███████████████████████████                 | 8/13 [00:01<00:00,  6.09it/s]
 69%|██████████████████████████████▍             | 9/13 [00:01<00:00,  5.97it/s]
 77%|█████████████████████████████████          | 10/13 [00:01<00:00,  5.88it/s]
 85%|████████████████████████████████████▍      | 11/13 [00:01<00:00,  5.82it/s]
 92%|███████████████████████████████████████▋   | 12/13 [00:01<00:00,  5.78it/s]
                                                                                
{'eval_loss': 7.303866386413574, 'eval_runtime': 3.0548, 'eval_samples_per_second': 251.733, 'epoch': 8.19}
 51%|████████████████▍               | 70000/136672 [7:01:40<6:34:17,  2.82it/s]
100%|███████████████████████████████████████████| 13/13 [00:02<00:00,  5.74it/s]
{'loss': 7.074, 'learning_rate': 2.6119426550461034e-05, 'epoch': 8.25}
{'loss': 7.0726, 'learning_rate': 2.5922066439307818e-05, 'epoch': 8.31}
{'loss': 7.0669, 'learning_rate': 2.572470632815461e-05, 'epoch': 8.37}
{'loss': 7.061, 'learning_rate': 2.5527346217001392e-05, 'epoch': 8.43}
{'loss': 7.0561, 'learning_rate': 2.5329986105848176e-05, 'epoch': 8.49}
{'loss': 7.0475, 'learning_rate': 2.5132625994694963e-05, 'epoch': 8.55}
{'loss': 7.0428, 'learning_rate': 2.4935265883541747e-05, 'epoch': 8.6}
{'loss': 7.0342, 'learning_rate': 2.473790577238853e-05, 'epoch': 8.66}
{'loss': 7.0328, 'learning_rate': 2.4540545661235318e-05, 'epoch': 8.72}
{'loss': 7.0223, 'learning_rate': 2.4343185550082105e-05, 'epoch': 8.78}
{'loss': 7.0208, 'learning_rate': 2.414582543892889e-05, 'epoch': 8.84}
{'loss': 7.008, 'learning_rate': 2.3948465327775673e-05, 'epoch': 8.9}
{'loss': 7.0004, 'learning_rate': 2.375110521662246e-05, 'epoch': 8.96}
 56%|██████████████████              | 76878/136672 [7:43:05<6:19:35,  2.63it/s]huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
{'loss': 6.9957, 'learning_rate': 2.3553745105469243e-05, 'epoch': 9.01}
{'loss': 6.9711, 'learning_rate': 2.335638499431603e-05, 'epoch': 9.07}
{'loss': 6.9602, 'learning_rate': 2.3159024883162818e-05, 'epoch': 9.13}
{'loss': 6.9568, 'learning_rate': 2.29616647720096e-05, 'epoch': 9.19}
{'loss': 6.946, 'learning_rate': 2.2764304660856385e-05, 'epoch': 9.25}
{'loss': 6.9348, 'learning_rate': 2.2566944549703172e-05, 'epoch': 9.31}
{'loss': 6.9287, 'learning_rate': 2.2369584438549956e-05, 'epoch': 9.37}
 59%|██████████████████▋             | 80000/136672 [8:01:59<5:44:09,  2.74it/s]huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)

  0%|                                                    | 0/13 [00:00<?, ?it/s]
 15%|██████▊                                     | 2/13 [00:00<00:00, 13.62it/s]
 23%|██████████▏                                 | 3/13 [00:00<00:01,  9.60it/s]
 31%|█████████████▌                              | 4/13 [00:00<00:01,  7.96it/s]
 38%|████████████████▉                           | 5/13 [00:00<00:01,  7.10it/s]
 46%|████████████████████▎                       | 6/13 [00:00<00:01,  6.61it/s]
 54%|███████████████████████▋                    | 7/13 [00:01<00:00,  6.31it/s]
 62%|███████████████████████████                 | 8/13 [00:01<00:00,  6.11it/s]
 69%|██████████████████████████████▍             | 9/13 [00:01<00:00,  5.96it/s]
 77%|█████████████████████████████████          | 10/13 [00:01<00:00,  5.89it/s]
 85%|████████████████████████████████████▍      | 11/13 [00:01<00:00,  5.82it/s]
 92%|███████████████████████████████████████▋   | 12/13 [00:01<00:00,  5.79it/s]
                                                                                
{'eval_loss': 7.048280239105225, 'eval_runtime': 3.0078, 'eval_samples_per_second': 255.667, 'epoch': 9.37}
 59%|██████████████████▋             | 80000/136672 [8:02:02<5:44:09,  2.74it/s]
100%|███████████████████████████████████████████| 13/13 [00:02<00:00,  5.75it/s]
{'loss': 6.9141, 'learning_rate': 2.2172224327396743e-05, 'epoch': 9.42}
{'loss': 6.9045, 'learning_rate': 2.1974864216243527e-05, 'epoch': 9.48}
{'loss': 6.8925, 'learning_rate': 2.1777504105090314e-05, 'epoch': 9.54}
{'loss': 6.884, 'learning_rate': 2.1580143993937098e-05, 'epoch': 9.6}
{'loss': 6.8624, 'learning_rate': 2.1382783882783882e-05, 'epoch': 9.66}
{'loss': 6.8577, 'learning_rate': 2.118542377163067e-05, 'epoch': 9.72}
{'loss': 6.8403, 'learning_rate': 2.0988063660477456e-05, 'epoch': 9.78}
{'loss': 6.8317, 'learning_rate': 2.079070354932424e-05, 'epoch': 9.83}
{'loss': 6.8236, 'learning_rate': 2.0593343438171027e-05, 'epoch': 9.89}
{'loss': 6.7964, 'learning_rate': 2.039598332701781e-05, 'epoch': 9.95}
 62%|████████████████████            | 85420/136672 [8:34:45<5:19:38,  2.67it/s]huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
{'loss': 6.7802, 'learning_rate': 2.0198623215864595e-05, 'epoch': 10.01}
{'loss': 6.7489, 'learning_rate': 2.0001263104711382e-05, 'epoch': 10.07}
{'loss': 6.7473, 'learning_rate': 1.980390299355817e-05, 'epoch': 10.13}
{'loss': 6.7273, 'learning_rate': 1.9606542882404953e-05, 'epoch': 10.18}
{'loss': 6.7127, 'learning_rate': 1.940918277125174e-05, 'epoch': 10.24}
{'loss': 6.6979, 'learning_rate': 1.921182266009852e-05, 'epoch': 10.3}
{'loss': 6.7022, 'learning_rate': 1.9014462548945307e-05, 'epoch': 10.36}
{'loss': 6.676, 'learning_rate': 1.8817102437792094e-05, 'epoch': 10.42}
{'loss': 6.6565, 'learning_rate': 1.8619742326638878e-05, 'epoch': 10.48}
{'loss': 6.6498, 'learning_rate': 1.8422382215485665e-05, 'epoch': 10.54}
 66%|█████████████████████           | 90000/136672 [9:02:23<4:38:50,  2.79it/s]huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)

  0%|                                                    | 0/13 [00:00<?, ?it/s]
 15%|██████▊                                     | 2/13 [00:00<00:00, 11.86it/s]
 23%|██████████▏                                 | 3/13 [00:00<00:01,  8.91it/s]
 31%|█████████████▌                              | 4/13 [00:00<00:01,  7.59it/s]
 38%|████████████████▉                           | 5/13 [00:00<00:01,  6.90it/s]
 46%|████████████████████▎                       | 6/13 [00:00<00:01,  6.46it/s]
 54%|███████████████████████▋                    | 7/13 [00:01<00:00,  6.22it/s]
 62%|███████████████████████████                 | 8/13 [00:01<00:00,  6.04it/s]
 69%|██████████████████████████████▍             | 9/13 [00:01<00:00,  5.92it/s]
 77%|█████████████████████████████████          | 10/13 [00:01<00:00,  5.83it/s]
 85%|████████████████████████████████████▍      | 11/13 [00:01<00:00,  5.83it/s]
 92%|███████████████████████████████████████▋   | 12/13 [00:01<00:00,  5.74it/s]
                                                                                
{'eval_loss': 6.71455717086792, 'eval_runtime': 3.0274, 'eval_samples_per_second': 254.011, 'epoch': 10.54}
 66%|█████████████████████           | 90000/136672 [9:02:26<4:38:50,  2.79it/s]
100%|███████████████████████████████████████████| 13/13 [00:02<00:00,  5.64it/s]
{'loss': 6.6393, 'learning_rate': 1.8225022104332453e-05, 'epoch': 10.59}
{'loss': 6.625, 'learning_rate': 1.8027661993179233e-05, 'epoch': 10.65}
{'loss': 6.6137, 'learning_rate': 1.783030188202602e-05, 'epoch': 10.71}
{'loss': 6.6062, 'learning_rate': 1.7632941770872807e-05, 'epoch': 10.77}
{'loss': 6.5899, 'learning_rate': 1.743558165971959e-05, 'epoch': 10.83}
{'loss': 6.5756, 'learning_rate': 1.7238221548566378e-05, 'epoch': 10.89}
{'loss': 6.5759, 'learning_rate': 1.7040861437413165e-05, 'epoch': 10.95}
 69%|██████████████████████          | 93962/136672 [9:26:15<4:31:17,  2.62it/s]huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
{'loss': 6.5581, 'learning_rate': 1.6843501326259946e-05, 'epoch': 11.0}
{'loss': 6.5305, 'learning_rate': 1.6646141215106733e-05, 'epoch': 11.06}
{'loss': 6.5277, 'learning_rate': 1.6448781103953517e-05, 'epoch': 11.12}
{'loss': 6.5167, 'learning_rate': 1.6251420992800304e-05, 'epoch': 11.18}
{'loss': 6.5077, 'learning_rate': 1.605406088164709e-05, 'epoch': 11.24}
{'loss': 6.4896, 'learning_rate': 1.5856700770493875e-05, 'epoch': 11.3}
{'loss': 6.4833, 'learning_rate': 1.565934065934066e-05, 'epoch': 11.36}
{'loss': 6.4699, 'learning_rate': 1.5461980548187446e-05, 'epoch': 11.41}
{'loss': 6.4594, 'learning_rate': 1.526462043703423e-05, 'epoch': 11.47}
{'loss': 6.4557, 'learning_rate': 1.5067260325881016e-05, 'epoch': 11.53}
{'loss': 6.4412, 'learning_rate': 1.4869900214727802e-05, 'epoch': 11.59}
{'loss': 6.4304, 'learning_rate': 1.4672540103574586e-05, 'epoch': 11.65}
{'loss': 6.4216, 'learning_rate': 1.4475179992421373e-05, 'epoch': 11.71}
 73%|█████████████████████▉        | 100000/136672 [10:02:40<3:41:22,  2.76it/s]huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)

  0%|                                                    | 0/13 [00:00<?, ?it/s]
 15%|██████▊                                     | 2/13 [00:00<00:00, 12.32it/s]
 23%|██████████▏                                 | 3/13 [00:00<00:01,  9.19it/s]
 31%|█████████████▌                              | 4/13 [00:00<00:01,  7.76it/s]
 38%|████████████████▉                           | 5/13 [00:00<00:01,  7.00it/s]
 46%|████████████████████▎                       | 6/13 [00:00<00:01,  6.54it/s]
 54%|███████████████████████▋                    | 7/13 [00:01<00:00,  6.26it/s]
 62%|███████████████████████████                 | 8/13 [00:01<00:00,  6.09it/s]
 69%|██████████████████████████████▍             | 9/13 [00:01<00:00,  5.94it/s]
 77%|█████████████████████████████████          | 10/13 [00:01<00:00,  5.86it/s]
 85%|████████████████████████████████████▍      | 11/13 [00:01<00:00,  5.80it/s]
 92%|███████████████████████████████████████▋   | 12/13 [00:01<00:00,  5.78it/s]
                                                                                
{'eval_loss': 6.445267200469971, 'eval_runtime': 3.0193, 'eval_samples_per_second': 254.698, 'epoch': 11.71}
 73%|█████████████████████▉        | 100000/136672 [10:02:43<3:41:22,  2.76it/s]
100%|███████████████████████████████████████████| 13/13 [00:02<00:00,  5.74it/s]
{'loss': 6.4072, 'learning_rate': 1.4277819881268158e-05, 'epoch': 11.77}
{'loss': 6.4026, 'learning_rate': 1.4080459770114942e-05, 'epoch': 11.82}
{'loss': 6.3867, 'learning_rate': 1.388309965896173e-05, 'epoch': 11.88}
{'loss': 6.3766, 'learning_rate': 1.3685739547808513e-05, 'epoch': 11.94}
{'loss': 6.3751, 'learning_rate': 1.3488379436655298e-05, 'epoch': 12.0}
 75%|██████████████████████▌       | 102504/136672 [10:17:49<3:33:09,  2.67it/s]huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
{'loss': 6.3455, 'learning_rate': 1.3291019325502086e-05, 'epoch': 12.06}
{'loss': 6.3366, 'learning_rate': 1.309365921434887e-05, 'epoch': 12.12}
{'loss': 6.3223, 'learning_rate': 1.2896299103195655e-05, 'epoch': 12.18}
{'loss': 6.3152, 'learning_rate': 1.2698938992042442e-05, 'epoch': 12.23}
{'loss': 6.3075, 'learning_rate': 1.2501578880889226e-05, 'epoch': 12.29}
{'loss': 6.3018, 'learning_rate': 1.2304218769736011e-05, 'epoch': 12.35}
{'loss': 6.2899, 'learning_rate': 1.2106858658582797e-05, 'epoch': 12.41}
{'loss': 6.2792, 'learning_rate': 1.1909498547429584e-05, 'epoch': 12.47}
{'loss': 6.2736, 'learning_rate': 1.1712138436276368e-05, 'epoch': 12.53}
{'loss': 6.2648, 'learning_rate': 1.1514778325123153e-05, 'epoch': 12.58}
{'loss': 6.2531, 'learning_rate': 1.1317418213969938e-05, 'epoch': 12.64}
{'loss': 6.2404, 'learning_rate': 1.1120058102816724e-05, 'epoch': 12.7}
{'loss': 6.2371, 'learning_rate': 1.092269799166351e-05, 'epoch': 12.76}
{'loss': 6.2326, 'learning_rate': 1.0725337880510295e-05, 'epoch': 12.82}
{'loss': 6.2183, 'learning_rate': 1.052797776935708e-05, 'epoch': 12.88}
 80%|████████████████████████▏     | 110000/136672 [11:02:58<2:40:54,  2.76it/s]huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)

  0%|                                                    | 0/13 [00:00<?, ?it/s]
 15%|██████▊                                     | 2/13 [00:00<00:00, 13.84it/s]
 23%|██████████▏                                 | 3/13 [00:00<00:01,  9.73it/s]
 31%|█████████████▌                              | 4/13 [00:00<00:01,  8.02it/s]
 38%|████████████████▉                           | 5/13 [00:00<00:01,  7.14it/s]
 46%|████████████████████▎                       | 6/13 [00:00<00:01,  6.62it/s]
 54%|███████████████████████▋                    | 7/13 [00:01<00:00,  6.32it/s]
 62%|███████████████████████████                 | 8/13 [00:01<00:00,  6.12it/s]
 69%|██████████████████████████████▍             | 9/13 [00:01<00:00,  5.98it/s]
 77%|█████████████████████████████████          | 10/13 [00:01<00:00,  5.88it/s]
 85%|████████████████████████████████████▍      | 11/13 [00:01<00:00,  5.81it/s]
 92%|███████████████████████████████████████▋   | 12/13 [00:01<00:00,  5.77it/s]
                                                                                
{'eval_loss': 6.283894062042236, 'eval_runtime': 2.9727, 'eval_samples_per_second': 258.688, 'epoch': 12.88}
 80%|████████████████████████▏     | 110000/136672 [11:03:01<2:40:54,  2.76it/s]
100%|███████████████████████████████████████████| 13/13 [00:02<00:00,  5.71it/s]
{'loss': 6.2137, 'learning_rate': 1.0330617658203866e-05, 'epoch': 12.94}
{'loss': 6.2008, 'learning_rate': 1.0133257547050651e-05, 'epoch': 12.99}
 81%|████████████████████████▍     | 111046/136672 [11:09:19<2:41:10,  2.65it/s]huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
{'loss': 6.1838, 'learning_rate': 9.935897435897435e-06, 'epoch': 13.05}
{'loss': 6.1763, 'learning_rate': 9.738537324744222e-06, 'epoch': 13.11}
{'loss': 6.1666, 'learning_rate': 9.541177213591008e-06, 'epoch': 13.17}
{'loss': 6.1558, 'learning_rate': 9.343817102437791e-06, 'epoch': 13.23}
{'loss': 6.1394, 'learning_rate': 9.146456991284578e-06, 'epoch': 13.29}
{'loss': 6.1367, 'learning_rate': 8.949096880131364e-06, 'epoch': 13.35}
{'loss': 6.1269, 'learning_rate': 8.751736768978148e-06, 'epoch': 13.4}
{'loss': 6.1176, 'learning_rate': 8.554376657824933e-06, 'epoch': 13.46}
{'loss': 6.1083, 'learning_rate': 8.35701654667172e-06, 'epoch': 13.52}
{'loss': 6.0931, 'learning_rate': 8.159656435518504e-06, 'epoch': 13.58}
{'loss': 6.0925, 'learning_rate': 7.96229632436529e-06, 'epoch': 13.64}
{'loss': 6.0817, 'learning_rate': 7.764936213212077e-06, 'epoch': 13.7}
{'loss': 6.0606, 'learning_rate': 7.567576102058861e-06, 'epoch': 13.76}
{'loss': 6.0548, 'learning_rate': 7.370215990905646e-06, 'epoch': 13.81}
{'loss': 6.0401, 'learning_rate': 7.172855879752431e-06, 'epoch': 13.87}
{'loss': 6.0262, 'learning_rate': 6.975495768599218e-06, 'epoch': 13.93}
{'loss': 6.0227, 'learning_rate': 6.778135657446002e-06, 'epoch': 13.99}
 88%|██████████████████████████▎   | 119588/136672 [12:00:46<1:48:07,  2.63it/s]huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
{'loss': 6.0063, 'learning_rate': 6.580775546292788e-06, 'epoch': 14.05}
 88%|██████████████████████████▎   | 120000/136672 [12:03:17<1:41:00,  2.75it/s]huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)

  0%|                                                    | 0/13 [00:00<?, ?it/s]
 15%|██████▊                                     | 2/13 [00:00<00:00, 12.13it/s]
 23%|██████████▏                                 | 3/13 [00:00<00:01,  9.06it/s]
 31%|█████████████▌                              | 4/13 [00:00<00:01,  7.70it/s]
 38%|████████████████▉                           | 5/13 [00:00<00:01,  6.94it/s]
 46%|████████████████████▎                       | 6/13 [00:00<00:01,  6.52it/s]
 54%|███████████████████████▋                    | 7/13 [00:01<00:00,  6.24it/s]
 62%|███████████████████████████                 | 8/13 [00:01<00:00,  6.05it/s]
 69%|██████████████████████████████▍             | 9/13 [00:01<00:00,  5.92it/s]
 77%|█████████████████████████████████          | 10/13 [00:01<00:00,  5.85it/s]
 85%|████████████████████████████████████▍      | 11/13 [00:01<00:00,  5.80it/s]
 92%|███████████████████████████████████████▋   | 12/13 [00:01<00:00,  5.77it/s]
                                                                                
{'eval_loss': 6.005683422088623, 'eval_runtime': 3.0079, 'eval_samples_per_second': 255.659, 'epoch': 14.05}
 88%|██████████████████████████▎   | 120000/136672 [12:03:20<1:41:00,  2.75it/s]
100%|███████████████████████████████████████████| 13/13 [00:02<00:00,  5.70it/s]
{'loss': 6.0035, 'learning_rate': 6.383415435139574e-06, 'epoch': 14.11}
{'loss': 5.9794, 'learning_rate': 6.186055323986359e-06, 'epoch': 14.17}
{'loss': 5.9894, 'learning_rate': 5.988695212833144e-06, 'epoch': 14.22}
{'loss': 5.9779, 'learning_rate': 5.7913351016799295e-06, 'epoch': 14.28}
{'loss': 5.9663, 'learning_rate': 5.593974990526715e-06, 'epoch': 14.34}
{'loss': 5.9561, 'learning_rate': 5.3966148793735005e-06, 'epoch': 14.4}
{'loss': 5.9553, 'learning_rate': 5.199254768220286e-06, 'epoch': 14.46}
{'loss': 5.9403, 'learning_rate': 5.0018946570670705e-06, 'epoch': 14.52}
{'loss': 5.9391, 'learning_rate': 4.804534545913857e-06, 'epoch': 14.58}
{'loss': 5.9305, 'learning_rate': 4.6071744347606414e-06, 'epoch': 14.63}
{'loss': 5.9186, 'learning_rate': 4.409814323607427e-06, 'epoch': 14.69}
{'loss': 5.9158, 'learning_rate': 4.212454212454213e-06, 'epoch': 14.75}
{'loss': 5.9109, 'learning_rate': 4.015094101300998e-06, 'epoch': 14.81}
{'loss': 5.9057, 'learning_rate': 3.817733990147783e-06, 'epoch': 14.87}
{'loss': 5.8993, 'learning_rate': 3.6203738789945687e-06, 'epoch': 14.93}
{'loss': 5.8948, 'learning_rate': 3.423013767841354e-06, 'epoch': 14.98}
 94%|██████████████████████████████  | 128130/136672 [12:52:13<53:24,  2.67it/s]huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
{'loss': 5.8858, 'learning_rate': 3.225653656688139e-06, 'epoch': 15.04}
{'loss': 5.8862, 'learning_rate': 3.028293545534925e-06, 'epoch': 15.1}
{'loss': 5.8761, 'learning_rate': 2.83093343438171e-06, 'epoch': 15.16}
{'loss': 5.8849, 'learning_rate': 2.6335733232284956e-06, 'epoch': 15.22}
 95%|██████████████████████████████▍ | 130000/136672 [13:03:31<40:43,  2.73it/s]huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
To disable this warning, you can either:
	- Avoid using `tokenizers` before the fork if possible
	- Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)

  0%|                                                    | 0/13 [00:00<?, ?it/s]
 15%|██████▊                                     | 2/13 [00:00<00:00, 11.94it/s]
 23%|██████████▏                                 | 3/13 [00:00<00:01,  8.96it/s]
 31%|█████████████▌                              | 4/13 [00:00<00:01,  7.68it/s]
 38%|████████████████▉                           | 5/13 [00:00<00:01,  6.91it/s]
 46%|████████████████████▎                       | 6/13 [00:00<00:01,  6.48it/s]
 54%|███████████████████████▋                    | 7/13 [00:01<00:00,  6.20it/s]
 62%|███████████████████████████                 | 8/13 [00:01<00:00,  6.03it/s]
 69%|██████████████████████████████▍             | 9/13 [00:01<00:00,  5.92it/s]
 77%|█████████████████████████████████          | 10/13 [00:01<00:00,  5.84it/s]
 85%|████████████████████████████████████▍      | 11/13 [00:01<00:00,  5.79it/s]
 92%|███████████████████████████████████████▋   | 12/13 [00:01<00:00,  5.75it/s]
                                                                                
{'eval_loss': 5.869149684906006, 'eval_runtime': 3.0066, 'eval_samples_per_second': 255.772, 'epoch': 15.22}
 95%|██████████████████████████████▍ | 130000/136672 [13:03:34<40:43,  2.73it/s]
100%|███████████████████████████████████████████| 13/13 [00:02<00:00,  5.72it/s]
{'loss': 5.8709, 'learning_rate': 2.436213212075281e-06, 'epoch': 15.28}
{'loss': 5.8655, 'learning_rate': 2.2388531009220665e-06, 'epoch': 15.34}
{'loss': 5.8624, 'learning_rate': 2.041492989768852e-06, 'epoch': 15.39}
{'loss': 5.8502, 'learning_rate': 1.8441328786156374e-06, 'epoch': 15.45}
{'loss': 5.8632, 'learning_rate': 1.6467727674624227e-06, 'epoch': 15.51}
{'loss': 5.8547, 'learning_rate': 1.4494126563092081e-06, 'epoch': 15.57}
{'loss': 5.8533, 'learning_rate': 1.2520525451559936e-06, 'epoch': 15.63}
{'loss': 5.8456, 'learning_rate': 1.0546924340027788e-06, 'epoch': 15.69}
{'loss': 5.8467, 'learning_rate': 8.573323228495642e-07, 'epoch': 15.75}
{'loss': 5.8556, 'learning_rate': 6.599722116963496e-07, 'epoch': 15.8}
{'loss': 5.848, 'learning_rate': 4.6261210054313503e-07, 'epoch': 15.86}
{'loss': 5.8519, 'learning_rate': 2.6525198938992043e-07, 'epoch': 15.92}
{'loss': 5.8452, 'learning_rate': 6.789187823670582e-08, 'epoch': 15.98}
{'train_runtime': 49426.0583, 'train_samples_per_second': 2.765, 'epoch': 16.0}
100%|████████████████████████████████| 136672/136672 [13:43:46<00:00,  2.77it/s]