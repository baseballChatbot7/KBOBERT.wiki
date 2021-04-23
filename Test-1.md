# Hyperparameter

```
    wp_tokenizer = BertWordPieceTokenizer(
        clean_text=True,
        handle_chinese_chars=True,
        strip_accents=False,
        lowercase=False,
        )

    wp_tokenizer.train(
        files='/opt/ml/code/KBOBERT/NEWS.txt',
        vocab_size=32000,
        min_frequency=2,
        show_progress=True,
        special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"],
        wordpieces_prefix="##"
        )

    wp_tokenizer.save_model('./')

    tokenizer = BertTokenizerFast(
        vocab_file="/opt/ml/code/KBOBERT/vocab.txt",
        max_len=64,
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
        max_position_embeddings=128,
        type_vocab_size=2,
        pad_token_id=0,
        position_embedding_type="absolute"
    )

    model = BertForPreTraining(config=config)
    model.num_parameters()

    dataset = TextDatasetForNextSentencePrediction(
        tokenizer=tokenizer,
        file_path='/opt/ml/code/KBOBERT/NEWS.txt',
        block_size=128,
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
        num_train_epochs=10,
        per_device_train_batch_size=1,
        save_steps=10000,
        save_total_limit=5,
        logging_steps=10000
        )

    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=dataset
        )

    trainer.train()

    trainer.save_model('./')
```

# Result

```print('1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 태그 아웃됐다.')```

```
print(nlp_fill('1회 선두타자가 중전 [MASK] 출루했으나 1사 후 2루 도루를 시도했다가 태그 아웃됐다.'))

[{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.9934116005897522, 'token': 2155, 'token_str': '안타로'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타를 출루했으나 1사 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.002619219711050391, 'token': 2237, 'token_str': '안타를'},
{'sequence': '[CLS] 1회 선두타자가 중전 적시타로 출루했으나 1사 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.0010490640997886658, 'token': 2174, 'token_str': '적시타로'},
{'sequence': '[CLS] 1회 선두타자가 중전 2루타로 출루했으나 1사 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.0007380637107416987, 'token': 2283, 'token_str': '2루타로'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타가 출루했으나 1사 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.0003587826213333756, 'token': 4453, 'token_str': '안타가'}]
```

```
print(nlp_fill('1회 선두타자가 중전 안타로 [MASK] 1사 후 2루 도루를 시도했다가 태그 아웃됐다.'))

[{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루해 1사 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.11166729778051376, 'token': 7594, 'token_str': '출루해'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했고 1사 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.08724402636289597, 'token': 4167, 'token_str': '출루했고'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루한 1사 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.07359643280506134, 'token': 3362, 'token_str': '출루한'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루하며 1사 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.06117159128189087, 'token': 7523, 'token_str': '출루하며'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루하자 1사 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.05002688616514206, 'token': 7562, 'token_str': '출루하자'}]
```

```
print(nlp_fill('1회 선두타자가 중전 안타로 출루했으나 [MASK] 후 2루 도루를 시도했다가 태그 아웃됐다.'))

[{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 2사 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.4472973942756653, 'token': 2035, 'token_str': '2사'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.28194448351860046, 'token': 2017, 'token_str': '1사'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 그 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.15032163262367249, 'token': 155, 'token_str': '그'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나, 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.014202872291207314, 'token': 13, 'token_str': ','},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 아웃 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.007281814701855183, 'token': 2610, 'token_str': '아웃'}]
```

```
print(nlp_fill('1회 선두타자가 중전 안타로 출루했으나 1사 후 [MASK] 도루를 시도했다가 태그 아웃됐다.'))

[{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.7105016708374023, 'token': 1984, 'token_str': '2루'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 3루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.06514059752225876, 'token': 2004, 'token_str': '3루'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 이중 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.014676517806947231, 'token': 12194, 'token_str': '이중'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 1루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.011101429350674152, 'token': 2126, 'token_str': '1루'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 폭투로 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.0041123307310044765, 'token': 3848, 'token_str': '폭투로'}]
```

```
print(nlp_fill('1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 [MASK] 시도했다가 태그 아웃됐다.'))

[{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.8693147301673889, 'token': 4313, 'token_str': '도루를'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루에 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.026034226641058922, 'token': 5006, 'token_str': '도루에'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 베이스를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.023497186601161957, 'token': 7212, 'token_str': '베이스를'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.011584081687033176, 'token': 2442, 'token_str': '도루'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루까지 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.009096614085137844, 'token': 12268, 'token_str': '도루까지'}]
```

```
print(nlp_fill('1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 [MASK] 아웃됐다.'))

[{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 홈에서 아웃됐다. [SEP]', 'score': 0.18152271211147308, 'token': 5249, 'token_str': '홈에서'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 태그 아웃됐다. [SEP]', 'score': 0.15302196145057678, 'token': 6021, 'token_str': '태그'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 2루에서 아웃됐다. [SEP]', 'score': 0.09460879117250443, 'token': 2524, 'token_str': '2루에서'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 땅볼로 아웃됐다. [SEP]', 'score': 0.026924289762973785, 'token': 2619, 'token_str': '땅볼로'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 3루에서 아웃됐다. [SEP]', 'score': 0.022199761122465134, 'token': 2563, 'token_str': '3루에서'}]
```

```
print(nlp_fill('1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 태그 [MASK] 됐다.'))

[{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 태그가 됐다. [SEP]', 'score': 0.21603496372699738, 'token': 1018, 'token_str': '##가'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 태그 아웃 됐다. [SEP]', 'score': 0.16608518362045288, 'token': 2610, 'token_str': '아웃'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 태그 아웃이 됐다. [SEP]', 'score': 0.028962522745132446, 'token': 18365, 'token_str': '아웃이'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 태그이 됐다. [SEP]', 'score': 0.027323223650455475, 'token': 1038, 'token_str': '##이'},
{'sequence': '[CLS] 1회 선두타자가 중전 안타로 출루했으나 1사 후 2루 도루를 시도했다가 태그 태그아웃 됐다. [SEP]', 'score': 0.02160843089222908, 'token': 10965, 'token_str': '태그아웃'}]
```

# Record

* {'loss': 9.153, 'learning_rate': 4.973179131218419e-05, 'epoch': 0.05}
* {'loss': 8.7275, 'learning_rate': 4.946358262436837e-05, 'epoch': 0.11}
* {'loss': 8.4877, 'learning_rate': 4.919537393655256e-05, 'epoch': 0.16}
* {'loss': 8.3739, 'learning_rate': 4.892716524873674e-05, 'epoch': 0.21}
* {'loss': 8.2594, 'learning_rate': 4.865895656092093e-05, 'epoch': 0.27}
* {'loss': 8.1946, 'learning_rate': 4.839074787310511e-05, 'epoch': 0.32}
* {'loss': 8.1359, 'learning_rate': 4.8122539185289296e-05, 'epoch': 0.38}
* {'loss': 8.0871, 'learning_rate': 4.785433049747348e-05, 'epoch': 0.43}
* {'loss': 8.0427, 'learning_rate': 4.7586121809657665e-05, 'epoch': 0.48}
* {'loss': 7.9353, 'learning_rate': 4.7317913121841846e-05, 'epoch': 0.54}
* {'loss': 7.9063, 'learning_rate': 4.7049704434026034e-05, 'epoch': 0.59}
* {'loss': 7.8517, 'learning_rate': 4.6781495746210215e-05, 'epoch': 0.64}
* {'loss': 7.7696, 'learning_rate': 4.65132870583944e-05, 'epoch': 0.7}
* {'loss': 7.7091, 'learning_rate': 4.624507837057858e-05, 'epoch': 0.75}
* {'loss': 7.6284, 'learning_rate': 4.597686968276277e-05, 'epoch': 0.8}
* {'loss': 7.5162, 'learning_rate': 4.570866099494695e-05, 'epoch': 0.86}
* {'loss': 7.4143, 'learning_rate': 4.544045230713114e-05, 'epoch': 0.91}
* {'loss': 7.3245, 'learning_rate': 4.517224361931532e-05, 'epoch': 0.97}
* {'loss': 7.2072, 'learning_rate': 4.490403493149951e-05, 'epoch': 1.02}
* {'loss': 7.1067, 'learning_rate': 4.463582624368369e-05, 'epoch': 1.07}
* {'loss': 7.0315, 'learning_rate': 4.436761755586788e-05, 'epoch': 1.13}
* {'loss': 6.9768, 'learning_rate': 4.409940886805206e-05, 'epoch': 1.18}
* {'loss': 6.9152, 'learning_rate': 4.3831200180236246e-05, 'epoch': 1.23}
* {'loss': 6.8308, 'learning_rate': 4.356299149242043e-05, 'epoch': 1.29}
* {'loss': 6.8001, 'learning_rate': 4.329478280460461e-05, 'epoch': 1.34}
* {'loss': 6.6961, 'learning_rate': 4.3026574116788796e-05, 'epoch': 1.39}
* {'loss': 6.5872, 'learning_rate': 4.2758365428972977e-05, 'epoch': 1.45}
* {'loss': 6.4734, 'learning_rate': 4.2490156741157164e-05, 'epoch': 1.5}
* {'loss': 6.4133, 'learning_rate': 4.2221948053341345e-05, 'epoch': 1.56}
* {'loss': 6.3273, 'learning_rate': 4.1953739365525526e-05, 'epoch': 1.61}
* {'loss': 6.2401, 'learning_rate': 4.1685530677709714e-05, 'epoch': 1.66}
* {'loss': 6.1477, 'learning_rate': 4.1417321989893895e-05, 'epoch': 1.72}
* {'loss': 6.1107, 'learning_rate': 4.114911330207808e-05, 'epoch': 1.77}
* {'loss': 6.0155, 'learning_rate': 4.0880904614262264e-05, 'epoch': 1.82}
* {'loss': 5.9524, 'learning_rate': 4.061269592644645e-05, 'epoch': 1.88}
* {'loss': 5.9074, 'learning_rate': 4.034448723863063e-05, 'epoch': 1.93}
* {'loss': 5.8597, 'learning_rate': 4.007627855081482e-05, 'epoch': 1.98}
* {'loss': 5.7495, 'learning_rate': 3.9808069862999e-05, 'epoch': 2.04}
* {'loss': 5.7039, 'learning_rate': 3.953986117518319e-05, 'epoch': 2.09}
* {'loss': 5.661, 'learning_rate': 3.927165248736737e-05, 'epoch': 2.15}
* {'loss': 5.6125, 'learning_rate': 3.900344379955156e-05, 'epoch': 2.2}
* {'loss': 5.5791, 'learning_rate': 3.873523511173574e-05, 'epoch': 2.25}
* {'loss': 5.5295, 'learning_rate': 3.8467026423919926e-05, 'epoch': 2.31}
* {'loss': 5.4774, 'learning_rate': 3.819881773610411e-05, 'epoch': 2.36}
* {'loss': 5.4635, 'learning_rate': 3.7930609048288295e-05, 'epoch': 2.41}
* {'loss': 5.4408, 'learning_rate': 3.7662400360472476e-05, 'epoch': 2.47}
* {'loss': 5.3995, 'learning_rate': 3.7394191672656664e-05, 'epoch': 2.52}
* {'loss': 5.3677, 'learning_rate': 3.7125982984840845e-05, 'epoch': 2.57}
* {'loss': 5.312, 'learning_rate': 3.685777429702503e-05, 'epoch': 2.63}
* {'loss': 5.3056, 'learning_rate': 3.658956560920921e-05, 'epoch': 2.68}
* {'loss': 5.2801, 'learning_rate': 3.63213569213934e-05, 'epoch': 2.74}
* {'loss': 5.2365, 'learning_rate': 3.605314823357758e-05, 'epoch': 2.79}
* {'loss': 5.1923, 'learning_rate': 3.578493954576177e-05, 'epoch': 2.84}
* {'loss': 5.1973, 'learning_rate': 3.551673085794595e-05, 'epoch': 2.9}
* {'loss': 5.1777, 'learning_rate': 3.524852217013014e-05, 'epoch': 2.95}
* {'loss': 5.1383, 'learning_rate': 3.498031348231432e-05, 'epoch': 3.0}
* {'loss': 5.0891, 'learning_rate': 3.471210479449851e-05, 'epoch': 3.06}
* {'loss': 5.069, 'learning_rate': 3.444389610668269e-05, 'epoch': 3.11}
* {'loss': 5.0318, 'learning_rate': 3.4175687418866876e-05, 'epoch': 3.16}
* {'loss': 5.0234, 'learning_rate': 3.390747873105106e-05, 'epoch': 3.22}
* {'loss': 5.0155, 'learning_rate': 3.3639270043235245e-05, 'epoch': 3.27}
* {'loss': 4.991, 'learning_rate': 3.3371061355419426e-05, 'epoch': 3.33}
* {'loss': 4.932, 'learning_rate': 3.310285266760361e-05, 'epoch': 3.38}
* {'loss': 4.9342, 'learning_rate': 3.2834643979787794e-05, 'epoch': 3.43}
* {'loss': 4.9183, 'learning_rate': 3.256643529197198e-05, 'epoch': 3.49}
* {'loss': 4.8663, 'learning_rate': 3.229822660415616e-05, 'epoch': 3.54}
* {'loss': 4.8823, 'learning_rate': 3.203001791634035e-05, 'epoch': 3.59}
* {'loss': 4.8588, 'learning_rate': 3.176180922852453e-05, 'epoch': 3.65}
* {'loss': 4.8295, 'learning_rate': 3.149360054070872e-05, 'epoch': 3.7}
* {'loss': 4.8067, 'learning_rate': 3.12253918528929e-05, 'epoch': 3.75}
* {'loss': 4.7712, 'learning_rate': 3.095718316507709e-05, 'epoch': 3.81}
* {'loss': 4.7649, 'learning_rate': 3.068897447726127e-05, 'epoch': 3.86}
* {'loss': 4.7851, 'learning_rate': 3.0420765789445453e-05, 'epoch': 3.92}
* {'loss': 4.7633, 'learning_rate': 3.0152557101629634e-05, 'epoch': 3.97}
* {'loss': 4.6688, 'learning_rate': 2.9884348413813822e-05, 'epoch': 4.02}
* {'loss': 4.6529, 'learning_rate': 2.9616139725998003e-05, 'epoch': 4.08}
* {'loss': 4.6619, 'learning_rate': 2.934793103818219e-05, 'epoch': 4.13}
* {'loss': 4.6799, 'learning_rate': 2.9079722350366372e-05, 'epoch': 4.18}
* {'loss': 4.6079, 'learning_rate': 2.881151366255056e-05, 'epoch': 4.24}
* {'loss': 4.6357, 'learning_rate': 2.854330497473474e-05, 'epoch': 4.29}
* {'loss': 4.6045, 'learning_rate': 2.8275096286918928e-05, 'epoch': 4.34}
* {'loss': 4.6179, 'learning_rate': 2.800688759910311e-05, 'epoch': 4.4}
* {'loss': 4.5472, 'learning_rate': 2.7738678911287297e-05, 'epoch': 4.45}
* {'loss': 4.5391, 'learning_rate': 2.7470470223471478e-05, 'epoch': 4.51}
* {'loss': 4.5434, 'learning_rate': 2.7202261535655666e-05, 'epoch': 4.56}
* {'loss': 4.5402, 'learning_rate': 2.6934052847839847e-05, 'epoch': 4.61}
* {'loss': 4.515, 'learning_rate': 2.6665844160024034e-05, 'epoch': 4.67}
* {'loss': 4.4823, 'learning_rate': 2.6397635472208215e-05, 'epoch': 4.72}
* {'loss': 4.4823, 'learning_rate': 2.6129426784392403e-05, 'epoch': 4.77}
* {'loss': 4.4626, 'learning_rate': 2.5861218096576584e-05, 'epoch': 4.83}
* {'loss': 4.4764, 'learning_rate': 2.5593009408760772e-05, 'epoch': 4.88}
* {'loss': 4.4213, 'learning_rate': 2.5324800720944953e-05, 'epoch': 4.94}
* {'loss': 4.4177, 'learning_rate': 2.505659203312914e-05, 'epoch': 4.99}
* {'loss': 4.3679, 'learning_rate': 2.4788383345313325e-05, 'epoch': 5.04}
* {'loss': 4.3397, 'learning_rate': 2.452017465749751e-05, 'epoch': 5.1}
* {'loss': 4.3675, 'learning_rate': 2.4251965969681694e-05, 'epoch': 5.15}
* {'loss': 4.356, 'learning_rate': 2.3983757281865878e-05, 'epoch': 5.2}
* {'loss': 4.2971, 'learning_rate': 2.371554859405006e-05, 'epoch': 5.26}
* {'loss': 4.3077, 'learning_rate': 2.3447339906234243e-05, 'epoch': 5.31}
* {'loss': 4.3001, 'learning_rate': 2.3179131218418428e-05, 'epoch': 5.36}
* {'loss': 4.2695, 'learning_rate': 2.2910922530602612e-05, 'epoch': 5.42}
* {'loss': 4.2853, 'learning_rate': 2.2642713842786796e-05, 'epoch': 5.47}
* {'loss': 4.2812, 'learning_rate': 2.237450515497098e-05, 'epoch': 5.53}
* {'loss': 4.2712, 'learning_rate': 2.2106296467155165e-05, 'epoch': 5.58}
* {'loss': 4.2719, 'learning_rate': 2.183808777933935e-05, 'epoch': 5.63}
* {'loss': 4.2501, 'learning_rate': 2.1569879091523534e-05, 'epoch': 5.69}
* {'loss': 4.2228, 'learning_rate': 2.1301670403707718e-05, 'epoch': 5.74}
* {'loss': 4.2024, 'learning_rate': 2.1033461715891902e-05, 'epoch': 5.79}
* {'loss': 4.2067, 'learning_rate': 2.0765253028076087e-05, 'epoch': 5.85}
* {'loss': 4.2414, 'learning_rate': 2.049704434026027e-05, 'epoch': 5.9}
* {'loss': 4.1942, 'learning_rate': 2.0228835652444455e-05, 'epoch': 5.95}
* {'loss': 4.1512, 'learning_rate': 1.996062696462864e-05, 'epoch': 6.01}
* {'loss': 4.131, 'learning_rate': 1.9692418276812824e-05, 'epoch': 6.06}
* {'loss': 4.1252, 'learning_rate': 1.942420958899701e-05, 'epoch': 6.12}
* {'loss': 4.1298, 'learning_rate': 1.9156000901181193e-05, 'epoch': 6.17}
* {'loss': 4.0907, 'learning_rate': 1.8887792213365377e-05, 'epoch': 6.22}
* {'loss': 4.0931, 'learning_rate': 1.861958352554956e-05, 'epoch': 6.28}
* {'loss': 4.0907, 'learning_rate': 1.8351374837733746e-05, 'epoch': 6.33}
* {'loss': 4.1001, 'learning_rate': 1.808316614991793e-05, 'epoch': 6.38}
* {'loss': 4.0822, 'learning_rate': 1.7814957462102115e-05, 'epoch': 6.44}
* {'loss': 4.0599, 'learning_rate': 1.75467487742863e-05, 'epoch': 6.49}
* {'loss': 4.0651, 'learning_rate': 1.7278540086470483e-05, 'epoch': 6.54}
* {'loss': 4.0518, 'learning_rate': 1.7010331398654668e-05, 'epoch': 6.6}
* {'loss': 4.0705, 'learning_rate': 1.6742122710838852e-05, 'epoch': 6.65}
* {'loss': 4.0797, 'learning_rate': 1.6473914023023036e-05, 'epoch': 6.71}
* {'loss': 4.0394, 'learning_rate': 1.620570533520722e-05, 'epoch': 6.76}
* {'loss': 4.0637, 'learning_rate': 1.5937496647391402e-05, 'epoch': 6.81}
* {'loss': 4.0402, 'learning_rate': 1.5669287959575586e-05, 'epoch': 6.87}
* {'loss': 4.0357, 'learning_rate': 1.540107927175977e-05, 'epoch': 6.92}
* {'loss': 4.0264, 'learning_rate': 1.5132870583943956e-05, 'epoch': 6.97}
* {'loss': 3.9884, 'learning_rate': 1.4864661896128141e-05, 'epoch': 7.03}
* {'loss': 3.9542, 'learning_rate': 1.4596453208312325e-05, 'epoch': 7.08}
* {'loss': 3.9622, 'learning_rate': 1.432824452049651e-05, 'epoch': 7.13}
* {'loss': 3.967, 'learning_rate': 1.4060035832680692e-05, 'epoch': 7.19}
* {'loss': 3.9482, 'learning_rate': 1.3791827144864877e-05, 'epoch': 7.24}
* {'loss': 3.9796, 'learning_rate': 1.3523618457049061e-05, 'epoch': 7.3}
* {'loss': 3.9856, 'learning_rate': 1.3255409769233245e-05, 'epoch': 7.35}
* {'loss': 3.9634, 'learning_rate': 1.298720108141743e-05, 'epoch': 7.4}
* {'loss': 3.9324, 'learning_rate': 1.2718992393601614e-05, 'epoch': 7.46}
* {'loss': 3.9349, 'learning_rate': 1.2450783705785798e-05, 'epoch': 7.51}
* {'loss': 3.9453, 'learning_rate': 1.2182575017969983e-05, 'epoch': 7.56}
* {'loss': 3.959, 'learning_rate': 1.1914366330154167e-05, 'epoch': 7.62}
* {'loss': 3.9753, 'learning_rate': 1.1646157642338351e-05, 'epoch': 7.67}
* {'loss': 3.9326, 'learning_rate': 1.1377948954522536e-05, 'epoch': 7.72}
* {'loss': 3.9052, 'learning_rate': 1.110974026670672e-05, 'epoch': 7.78}
* {'loss': 3.8969, 'learning_rate': 1.0841531578890904e-05, 'epoch': 7.83}
* {'loss': 3.8937, 'learning_rate': 1.0573322891075089e-05, 'epoch': 7.89}
* {'loss': 3.9188, 'learning_rate': 1.0305114203259273e-05, 'epoch': 7.94}
* {'loss': 3.9049, 'learning_rate': 1.0036905515443456e-05, 'epoch': 7.99}
* {'loss': 3.8547, 'learning_rate': 9.76869682762764e-06, 'epoch': 8.05}
* {'loss': 3.8373, 'learning_rate': 9.500488139811825e-06, 'epoch': 8.1}
* {'loss': 3.8284, 'learning_rate': 9.232279451996009e-06, 'epoch': 8.15}
* {'loss': 3.8556, 'learning_rate': 8.964070764180193e-06, 'epoch': 8.21}
* {'loss': 3.8432, 'learning_rate': 8.695862076364378e-06, 'epoch': 8.26}
* {'loss': 3.8246, 'learning_rate': 8.427653388548562e-06, 'epoch': 8.31}
* {'loss': 3.8259, 'learning_rate': 8.159444700732746e-06, 'epoch': 8.37}
* {'loss': 3.8546, 'learning_rate': 7.89123601291693e-06, 'epoch': 8.42}
* {'loss': 3.8477, 'learning_rate': 7.623027325101115e-06, 'epoch': 8.48}
* {'loss': 3.8188, 'learning_rate': 7.354818637285299e-06, 'epoch': 8.53}
* {'loss': 3.8091, 'learning_rate': 7.086609949469483e-06, 'epoch': 8.58}
* {'loss': 3.8022, 'learning_rate': 6.818401261653667e-06, 'epoch': 8.64}
* {'loss': 3.8206, 'learning_rate': 6.5501925738378516e-06, 'epoch': 8.69}
* {'loss': 3.8307, 'learning_rate': 6.281983886022036e-06, 'epoch': 8.74}
* {'loss': 3.7952, 'learning_rate': 6.013775198206221e-06, 'epoch': 8.8}
* {'loss': 3.7787, 'learning_rate': 5.7455665103904055e-06, 'epoch': 8.85}
* {'loss': 3.8094, 'learning_rate': 5.477357822574589e-06, 'epoch': 8.9}
* {'loss': 3.7919, 'learning_rate': 5.209149134758773e-06, 'epoch': 8.96}
* {'loss': 3.7794, 'learning_rate': 4.940940446942958e-06, 'epoch': 9.01}
* {'loss': 3.7567, 'learning_rate': 4.672731759127142e-06, 'epoch': 9.07}
* {'loss': 3.7631, 'learning_rate': 4.404523071311326e-06, 'epoch': 9.12}
* {'loss': 3.753, 'learning_rate': 4.136314383495511e-06, 'epoch': 9.17}
* {'loss': 3.7269, 'learning_rate': 3.868105695679695e-06, 'epoch': 9.23}
* {'loss': 3.7701, 'learning_rate': 3.599897007863879e-06, 'epoch': 9.28}
* {'loss': 3.7532, 'learning_rate': 3.3316883200480634e-06, 'epoch': 9.33}
* {'loss': 3.7399, 'learning_rate': 3.0634796322322473e-06, 'epoch': 9.39}
* {'loss': 3.7094, 'learning_rate': 2.7952709444164317e-06, 'epoch': 9.44}
* {'loss': 3.7561, 'learning_rate': 2.527062256600616e-06, 'epoch': 9.49}
* {'loss': 3.7142, 'learning_rate': 2.2588535687848004e-06, 'epoch': 9.55}
* {'loss': 3.7477, 'learning_rate': 1.9906448809689843e-06, 'epoch': 9.6}
* {'loss': 3.6942, 'learning_rate': 1.7224361931531687e-06, 'epoch': 9.66}
* {'loss': 3.7342, 'learning_rate': 1.4542275053373528e-06, 'epoch': 9.71}
* {'loss': 3.739, 'learning_rate': 1.1860188175215374e-06, 'epoch': 9.76}
* {'loss': 3.7077, 'learning_rate': 9.178101297057215e-07, 'epoch': 9.82}
* {'loss': 3.7312, 'learning_rate': 6.496014418899058e-07, 'epoch': 9.87}
* {'loss': 3.7291, 'learning_rate': 3.8139275407408996e-07, 'epoch': 9.92}
* {'loss': 3.724, 'learning_rate': 1.1318406625827425e-07, 'epoch': 9.98}
* {'train_runtime': 62432.9357, 'train_samples_per_second': 29.86, 'epoch': 10.0}
* 100%|██████████████████████████████| 1864220/1864220 [17:20:32<00:00, 29.86it/s]