---
layout: post
title: "Multi-Slice Trajectories"
date: 2026-12-13
description: "Tracking how word meanings shift across multiple time windows using chained and reference-frame embedding alignment."
tags: notes
---

In the earlier note, we learned about how and why Orthogonal Procrustes are used to align embedding spaces. But comparing only the starting and ending slices tells us about total drift, not how the shift unfolded across many years. Take, for example, the word “cloud”. For many years the word “cloud” meant a meteorological term, associated with “rain”, “sky” and “weather”. Over time and with the development of technology, the word “cloud” was associated with “computers”, “storage”, “data”. This is an example of a gradual drift in semantic change. Another example is the usage of the word “quarantine” or “lockdown” during the year 2020, where the entire world was dealing with a virus outbreak. However, before COVID-19, the word “lockdown” was limited to prisons, security or school drills. Around a major news event like ship grounding, the word “iceberg” can be used more often in news and over social media. During this window, the term’s neighbors slightly tilt towards trading, shipping and maritime. Once the coverage fades, its neighborhood shifts back to its normal baseline. All of these changes matter, especially for computational linguists and lexicographers tracking how words broaden, narrow or re-orient themselves over decades instead of just looking at two static points, and social/political researchers studying how framing, grievances, or political/economic concept shifts evolve over time or react to real-world shocks.

There exist two main ways that can be used to solve this problem: 1) Chained (Sequential) Alignment and 2) Reference-frame (Anchor-slice) alignment.

In chained alignment, every window is anchored to the one right before it. These step-to-step shifts are easy to observe since the vocabulary and context distribution are usually closest between neighbouring slices. The main drawback of this approach is that each estimated rotation $Q$ has a small estimation noise from anchor sampling, dataset size or local shifts. Over many steps, these small errors compound, so a word in $t_{20}$ has errors accumulated from every step before it. Chained alignment is used when the data consists of short timelines with smooth and continuous evolution, where neighbouring slices overlap heavily and step-to-step transitions are a strict requirement.

In reference-frame alignment, each slice gets its own independent rotation into the common reference space, without passing through intermediate slices. We pick one shared reference space, most often the baseline period, the central slice or the high-coverage anchor period and align every other slice $t_k$ directly into that frame using $Q_{k \to \text{ref}}$. The main drawback of this approach is that every comparison is framed relative to that chosen reference slice. If the reference window has noisy estimates, or shaky vocabulary relative to later eras, that bias can affect how all other slices look when projected onto it. This technique fits best when the corpus consists of longer timelines, where we want to avoid compounding chain drift and compare slices consistently against a shared baseline.

Let’s consider an example to illustrate the use of both these methods. In this example, we are tracking a stable anchor word (“tea”, “for”), alongside a drifting target word “cloud”across 1950, 1985 and 2020.

### 1. Reference-Frame Alignment

Let us pick 1950 ($t_1$) as the reference coordinate frame and estimate a direct rotation matrix for every other slice into $t_1$:

- Align 1985 ($t_2$) directly to 1950 ($t_1$) using $Q_{21}$ computed from anchor words like "tea" and "for".
- Align 2020 ($t_3$) directly to 1950 ($t_1$) using $Q_{31}$ computed from the same anchors.
- After mapping, $w_{\text{tea}}(1985)$ and $w_{\text{tea}}(2020)$ both land right next to $w_{\text{tea}}(1950)$ within a single window's noise margin (0.05).
- $w_{\text{cloud}}$ moves along a clean trajectory from 1950 to 1985 to 2020, and neither 1985 nor 2020 carries extra alignment error from passing through another slice first.

> **Note:** Every slice is judged relative to 1950. If an anchor word like "tea" becomes less frequent in a niche sub-corpus or picks up a slang sense in one window, its estimate in that slice can still pull $Q_{k1}$.

### 2. Chained Alignment

Instead of mapping every slice back to 1950, you align adjacent windows sequentially:

1. Align 1985 ($t_2$) to 1950 ($t_1$) using $Q_{21}$.
2. Align 2020 ($t_3$) to 1985 ($t_2$) using $Q_{32}$, then apply $Q_{21}$ to bring it into the 1950 frame:

$$w(2020) = Q_{21}Q_{32}w(2020)$$

- Suppose $Q_{32}$ has a tiny estimation error of +0.04 and $Q_{21}$ has an error of +0.04 in the same direction.
- When multiplied together across steps, those small estimation errors compound—so even a stationary anchor word like "tea" in 2020 can show slightly more residual jitter (0.08) than under direct reference alignment.
- Over 10 or 20 slices, chained error accumulation becomes noticeable, whereas a direct reference map keeps each slice's alignment error bound to a single estimation step.

As seen above, these interpretations can sometimes include a noisy corpus, unstable anchor words which can lead to poor analysis of the results. Here are some steps one can take when reading trajectories without misinterpreting noise:

1. Nearest neighbour inspection along the timeline - top neighbours at key windows show what made the trajectory curve move up there.
2. Corpus gaps and uneven windows - unequal time intervals, sparse slices or vocabulary changes across windows can create fake jumps if treated as uniform steps.
3. Step-to-step change vs. Cumulative change - cumulative change only shows net divergence. Viewing this change on a step-to-step basis allows us to see when the change happened.

In this chapter, we have learned how words used in multiple time periods can be tracked, two alignment solutions to this challenge and some key caveats to keep in mind before reading the results of multi-slice trajectories.
