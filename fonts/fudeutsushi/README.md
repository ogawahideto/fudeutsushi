# 筆うつし (Fudeutsushi)

既存のフォントの字を `fude.py` で筆書き風に描き直した、改変版フォントのシリーズです。
どれも無料で、個人でも商用でも使えます。

| フォント名 | ファイル | 書風 | 元のフォント |
|---|---|---|---|
| 筆うつし 楷書<br>Fudeutsushi Kaisho | [`klee/FudeutsushiKaisho-Regular.ttf`](klee/FudeutsushiKaisho-Regular.ttf) | 楷書風 | Klee One |
| 筆うつし 行書<br>Fudeutsushi Gyosho | [`klee/FudeutsushiGyosho-Regular.ttf`](klee/FudeutsushiGyosho-Regular.ttf) | 行書風(かすれあり) | Klee One |
| 筆うつし ゴシック<br>Fudeutsushi Gothic | [`noto/FudeutsushiGothic-Regular.ttf`](noto/FudeutsushiGothic-Regular.ttf) | 楷書風(ゴシック体の骨格) | Noto Sans JP |
| 筆うつし ひで楷書<br>Fudeutsushi Hide Kaisho | [`hide/FudeutsushiHideKaisho-Regular.ttf`](hide/FudeutsushiHideKaisho-Regular.ttf) | 楷書風(作者の字のくせ入り) | Klee One を作者の筆跡に合わせて変形したもの |
| 筆うつし ひで行書<br>Fudeutsushi Hide Gyosho | [`hide/FudeutsushiHideGyosho-Regular.ttf`](hide/FudeutsushiHideGyosho-Regular.ttf) | 行書風(作者の字のくせ入り) | 同上 |

「行書」は、かすれと筆の勢いを付けたものです。点画の続け字や省略はありません。

## 見本

灰色が変換前、黒が変換後です。

### 筆うつし 楷書
![筆うつし 楷書](klee/FudeutsushiKaisho.png)

### 筆うつし 行書
![筆うつし 行書](klee/FudeutsushiGyosho.png)

### 筆うつし ゴシック
![筆うつし ゴシック](noto/FudeutsushiGothic.png)

### 筆うつし ひで楷書
![筆うつし ひで楷書](hide/FudeutsushiHideKaisho.png)

### 筆うつし ひで行書
![筆うつし ひで行書](hide/FudeutsushiHideGyosho.png)

## 収録文字

英数字、かな、記号と漢字です。漢字は、楷書・行書・ゴシックが第二水準までの6,356字、ひで楷書・ひで行書が第一水準の範囲の2,966字です(「鬱」など、一部の常用漢字はありません)。
★ 〓 【 】 ¶ など、塗りつぶしのある記号は形が崩れます。

## ライセンス

[SIL Open Font License 1.1](https://openfontlicense.org/) です。全文は各フォルダの `OFL.txt` にあります。

- 印刷物、Web、動画、ロゴなどに自由に使えます。作ったものに、このライセンスは及びません。
- 再配布や同梱をするときは、著作権表示とライセンス(`OFL.txt`)を必ず付けてください。
- フォントだけを単体で販売することはできません。
- 改変したものを配布するときも、同じ OFL 1.1 にしてください。
- 無保証です。

### 著作権表示

| フォルダ | 元のフォントの著作権表示 | 改変 |
|---|---|---|
| `klee/` `hide/` | Copyright 2020 The Klee Project Authors (https://github.com/fontworks-fonts/Klee) | Modifications copyright 2026 Hideto Ogawa |
| `noto/` | Copyright 2014-2021 Adobe (http://www.adobe.com/), with Reserved Font Name 'Source' | Modifications copyright 2026 Hideto Ogawa |

### 元のフォントからの変更点

- `klee/` `noto/`: 字形を筆書き風に描き直し、収録文字を第二水準漢字までに絞り、名前を変えました。
- `hide/`: Klee One の字形を作者の筆跡に合わせて変形し(KuseFont を使用)、さらに筆書き風に描き直して、名前を変えました。

元のフォントの作者や権利者が、制作・推奨したものではありません。
「Klee」は Fontworks Inc.、「Source」は Adobe、「Noto」は Google LLC の商標です。
