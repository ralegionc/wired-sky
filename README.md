# Wired Sky

When the Pacific off Peru gets warm, it rains more in California. The weather in one place depends on places thousands of kilometres away. But which depends on which?

I built a wiring diagram of the climate from 85 years of data. **And then I checked whether the new AI climate models have the same wires. Most of them do well.**

![The strongest long-distance connections](figures/atlas.png)

**The best way in is the [interactive story](https://ralegionc.github.io/wired-sky/).** It shows one idea at a time, and you can watch the great El Niño of 1997 month by month.

## Just because two things happen together...

...one doesn't have to cause the other. When ice cream sales go up, more people drown. The reason is the summer.

It's the same with climate. If region A and region C move together, that may only be because of B in between. So I use a method for **causal discovery** (PCMCI+). For each pair, it asks: is there still a connection when I already know everything else? If not, it removes the wire. And if A always changes one month *before* B, the wire gets a direction.

## How I did it

**1.** I started with ERA5, the best reconstruction of past weather, from 1940 to 2024.

**2.** I summarised the world in 44 regions that each behave as one, such as "the El Niño region".

**3.** I looked for wires between them.

**4.** I did the same with 86 runs of 19 climate models and compared the diagrams. Eight of these models are AI.

## What I found

**The ocean mostly listens.** Where one goes first, it's nearly always the air, and the ocean follows a month later. I didn't find a single case the other way round. At this speed, the wind leads.

**El Niño works through rain.** There's no direct wire from the warm water to the weather over North America. It goes in two steps: warm water moves the rain, and the rain moves the air.

**The AI models passed.** I'd expected them to confuse things. In the training data, warm water and certain winds always appear together. So an AI might think the water *causes* the wind. Six of the eight didn't fall for it. One clearly did, and another has steady wires, but the wrong ones.

**The wiring hasn't changed** noticeably since 1940.

## My own checks

I'd written down tests beforehand that could go wrong, and several did. One example: I'd demanded a *direct* wire from El Niño to North America. Because it goes via the rain, the test failed. Everything is in the write-up.

## Try it yourself

```bash
git clone https://github.com/ralegionc/wired-sky
cd wired-sky
pip install -r requirements.txt
python -m http.server 8000 --directory docs
```

Then open http://localhost:8000 for the story and http://localhost:8000/explore.html for all wires. How to calculate everything yourself is in the technical write-up.

## What it can't tell you

- **"Causal" comes with conditions.** If I overlook something important, a wire can be wrong.
- **I work with months.** Whatever happens within days isn't visible.
- **It isn't a forecast.**

## Finding your way around the code

| File | What it does |
|---|---|
| `src/regions.py` | Divides the world into regions |
| `src/causal.py` | Looks for the wires |
| `src/atlas.py` | Draws the diagram |
| `src/audit.py` | Compares the models |
| `src/k0_synthetic.py` | Tests the method on invented climate |

Start with `causal.py`.

## Want the details?

The [technical write-up](docs/TECHNICAL.md) has all results, and [PLAN.md](PLAN.md) what I wrote down beforehand.
