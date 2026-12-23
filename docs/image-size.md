# Does a small picture need enlarging? Image tokens, model by model

**It depends on the model, so measure it.** A vision model does not read pixels. It cuts a picture into blocks and gets about one token per block. An MNIST digit is 28 x 28 pixels, so most of our models get it as one single block. Two of them need more:

- **Claude Haiku 5.5** reads 85% of the digits right from one block and 94% from four or more. RUSH sends it every digit 8 times as wide and high.
- **GPT-6 Luna through the Decisions API** goes from 88% to 96% at twice the width and height. RUSH sends it that size.

Luna as a judge already reads 97% at the original size, and larger digits make it worse. The Gemini models give every picture the same number of tokens, whatever its size.

**The dataset stays the standard MNIST.** The image files are 28 x 28 pixels as always. A digit is enlarged only while the request is built: the same picture, nothing cropped, nothing added, the same label. Scores for enlarged digits always say so.

## What each model gets

Input tokens for one picture, without the text around it:

| Model | Job in RUSH | How a picture is counted | Digit, 28 px | Digit, 56 px | Digit, 224 px | Photo, 1,024 px |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Claude Haiku 5.5 | Judge | 1 per block of 28 x 28 pixels, plus about 4 per picture | 1 | 4 | **64** | 1,369 |
| GPT-6 Luna | Judge | 1.2 per block of 32 x 32 pixels, rounded up | **2** | 5 | 59 | 1,229 |
| Gemini 3.5 Flash-Lite | Judge | Fixed, whatever the size | **1,089** | 1,089 | 1,089 | 1,089 |
| Luna through the Decisions API | Reads trees | 1 per block of 32 x 32 pixels | 1 | **4** | 49 | 1,024 |
| Gemini Decision 2 | Reads trees | Fixed, whatever the size | **about 1,089** | about 1,089 | about 1,089 | about 1,089 |
| GPT-6.3 Astra | Writes the rules | As Luna | **2** | 5 | 59 | 1,229 |

**Bold is what RUSH sends.** The enlargement changes the bill by less than a cent per 1,000 digits.

## What larger digits do to the answers

![Right answers by picture size, one panel per model](image-size.svg)

Right answers of 1,920 training digits with the simple question, "Review the image and return the digit in the image (0–9)." Two numbers are two readings or more. An empty field was not tested.

| Model | 28 px | 56 px | 112 px | 224 px | 448 px |
| --- | ---: | ---: | ---: | ---: | ---: |
| Claude Haiku 5.5 | 1,623 to 1,646 | 1,805 | 1,801 | **1,792 to 1,802** | 1,801 |
| GPT-6 Luna | **1,867** | 1,852 | 1,832 | 1,820 | |
| Luna through the Decisions API | 1,690 | **1,847** | 1,801 | 1,789 | |
| Gemini Decision 2 | **1,810** | | | 1,824 | |

- **One block is too little, more than enough can hurt.** Haiku gains 9 points from one block to four, and nothing after that. Luna loses two to three points in both of its jobs once a digit is spread over many blocks.
- **The differences are far beyond chance,** p below 0.001 on the same digits, for Haiku from 28 to 56, for Luna through the Decisions API from 56 to each other size, and for Luna as a judge from 28 to 224. Gemini Decision 2 may gain a little at 224 pixels, but that can be chance (p 0.1), so it keeps the original.
- **Stronger models are not held back by the original size, with one exception.** They read the 395 of these digits that Luna is unsure about, one reading per size. GPT-6.3 Astra, which writes our rules, gets 370, 373, 370 and 372 right at 28, 56, 112 and 224 pixels. Gemini Helium gets 362, 367 and 368 at 28, 56 and 224, and Gemini 3.8 Flash 349, 354 and 348. All of that can be chance. GPT-6.2 Sol is the exception, with 354 at 28 pixels and 375 at 56 (p < 0.001).
- **Gemini 3.5 Flash-Lite** was not tested at other sizes. It gets 1,089 tokens for a digit either way, and reads 95% of the validation digits right at the original size.

### A rule in the prompt needs more

The simple question hides the worst fault. With one learned rule in the prompt, Haiku gave some digits the answer of the digit before, for a whole stretch of a request:

| Haiku, ten digits per request, with a rule | 28 px | 56 px | 224 px |
| --- | ---: | ---: | ---: |
| Requests with answers shifted by one digit | 19 to 56 of 174 | 58 of 192 | 0 to 2 of 175 |

At 56 pixels the same rule cost 218 of 1,805 right answers. So four blocks are enough to see a digit, but not to keep ten digits in order. That is why Haiku gets 224 pixels, and why the first digits study was [stopped and started again](../EXPERIMENTS.md#digit-size-test--22-december-2026).

**Luna shows no such shift** at the original size, neither with a rule on digits nor on photos.

## How each provider counts

- **Claude:** one token per block of 28 x 28 pixels, `⌈width / 28⌉ × ⌈height / 28⌉`. A small picture is not enlarged. The [vision guide](https://platform.claude.com/docs/en/build-with-claude/vision) warns that Claude "might hallucinate or make mistakes when interpreting low-quality, rotated, or very small images under 200 pixels".
- **OpenAI:** blocks of 32 x 32 pixels, `⌈width / 32⌉ × ⌈height / 32⌉`, times 1.2 for the GPT-6 models we use as judges and as writer. Resizing works ["without enlarging smaller images"](https://developers.openai.com/api/docs/guides/images-vision). The guide does not list Luna by name and says nothing about the Decisions API.
- **Gemini:** a token budget per picture, whatever its size. The [default for images](https://ai.google.dev/gemini-api/docs/media-resolution) is about 1,120 tokens, and we are billed 1,089 for a digit and for a photo.
- **How we counted.** For the judges and Astra, the providers' own free token count of a request with ten pictures, minus the same request without them. It fits the bills of real requests. For the Decisions models, the bills of the same picture in different sizes. Gemini Decision 2 costs the same at every size, so its number is taken over from Flash-Lite.

## Before a new model or a new area

1. **Count the blocks.** Find the smallest thing the label depends on, and how many blocks it covers in the size you send. One block is a warning sign, for a digit as for small text in a photo.
2. **Test two or three sizes** on training images with the simple question. It costs a few cents.
3. **Test again with a rule in the prompt,** and in every way the model will be asked: ten pictures per request, one picture, a tree's yes or no question. Compare the wrong answers with the label of the picture before. Chance is about one in ten for digits and one in two for photos.
4. **Set the size where the model is defined,** so that it holds for the judge, the graph and the tree alike: `min_image_edge` on a judge's client ([`anthropic_client.py`](../pipeline/providers/anthropic_client.py)) or in `DECISIONS_APIS` ([`decisions.py`](../pipeline/providers/decisions.py)). A picture whose longest edge is shorter is enlarged by the smallest whole factor that reaches it. It is never cropped.
5. **Say the size with every score,** and do not pool scores of different sizes. Haiku's digit scores from before 23 December 2026 are for 28 pixels, and so are those of Luna through the Decisions API.

Photos are hardly affected: 3 of the 3,920 GenAI photos in the first round were smaller than 200 pixels, so Haiku gets those enlarged.
