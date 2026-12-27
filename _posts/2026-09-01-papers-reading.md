---
layout: post
title: Papers I'm Reading
date: 2026-09-01
description: A running log of papers I'm reading and what I'm taking away from them.
tags: [reading]
---

## August 2026

**Röttger et al. (2022) — "Two Contrasting Data Annotation Paradigms for Subjective NLP Tasks"**

Descriptive annotation captures how people actually use language; prescriptive annotation enforces a fixed definition. Neither paradigm addresses construct instability across communities. That's the gap my work sits in.

---

**Kozlowski, Taddy & Evans (2019) — "The Geometry of Culture"**

Word embeddings capture cultural meaning as geometric relationships. Gender and class associations shift diachronically (across time). My work shows the same instability synchronically (across communities at the same time). Motivates community-specific word embeddings as a reference-free evaluation approach.

---

**Horta Ribeiro et al. (2023) — "Deplatforming did not decrease Parler users' activity on fringe social media"**

Deplatforming is ineffective at the aggregate level. Fringe activity increased after Parler was taken down. My work adds the individual-level mechanism: casual users disappear, the most extreme users migrate. Together: the aggregate finding is explained by who migrates.

---

**Sap et al. (2022) — "Annotators with Attitudes"**

Annotator demographics and beliefs systematically bias toxicity ratings. Same instability at the annotator level as I found at the community level. Single annotator limitation in my work is more serious than I initially acknowledged.

---

**de Kock (2024) — "Jointly modelling the evolution of social structure and language in online extremist groups"**

Dynamic user embeddings and K-means clustering find sub-communities that co-evolve in language and structure. Future work: bot detection via temporal user embeddings. My 10-lifetime-post threshold doesn't filter bots.

---

**Li et al. (2026) — "The Proxy Presumption: From Semantic Embeddings to Valid Social Measures"**

Geometric distance in embedding space is an unreliable proxy for social constructs without explicit validation. Embeddings conflate the target construct with confounds like topic and style. Their Construct Validity Protocol addresses this. My work provides empirical evidence of this problem: the word "poor" in embedding space conflates financial hardship with unrelated uses, producing systematic misclassification.

---

**Plaza-del-Arco et al. — "Respectful or Toxic? Using Zero-Shot Learning with Language Models to Detect Hate Speech"**

Zero-shot learning with prompting is comparable to fine-tuned models, especially for under-resourced languages. Prompt selection matters a lot, different prompts give very different results. They don't address construct instability and assume hate speech has a stable definition across contexts. Possible future direction: try zero-shot learning with prompting.

---

## September 2026

**Nefriana et al. — "Leader-driven or Leaderless: How Participation Structure Sustains Engagement and Shapes Narratives in Online Hate Communities"**

Differences in groups and leaders of antisemitic and Islamophobic content. In antisemitic communities, the agenda is more diverse; in Islamophobic communities, topics are narrower. Spike in activity during the Israel-Hamas war. Connects to my finding that toxicity is carried by a small group of people. Policymakers need to know the effects of blanket bans, as this doesn't reduce hate speech propagation.

---

**Umansky et al. (2026) — "Improving Hate Speech Detection with Large Language Models"**

Better annotations lead to better model performance, trained RAs outperformed crowd workers and citizen scientists. LLMs lack context and domain-specificity. Fine-tuning with high-quality domain-specific annotations is crucial. Parallel finding: human-labeled posts (F1=0.59) outperformed LLM-labeled expansion (F1=0.55). Cite for IAA experiment: shows that without deep understanding of the work, annotation is unreliable.

---

**Ross et al. (2016) — "Measuring the Reliability of Hate Speech Annotations: The Case of the European Refugee Crisis"**

Giving annotators a definition didn't improve agreement. Annotators relied on personal feelings rather than the definition. Inter-annotator agreement was low overall (Krippendorff's alpha 0.19-0.38). Two connections to my work: confirms hate speech is inherently unstable as a construct (same as economic grievance); shows why crowd workers fail (consistent with Donnay et al.). My two-annotator design is stronger than what Ross tested. Pagel and I are domain experts who have read thousands of these posts, not random crowd workers.

---

**Hosseinmardi et al. (2021) — "Examining the Consumption of Radical Content on YouTube"**

Far-right content consumers on YouTube are a small and stable percentage. Connects to my finding that very few users migrated to ExtremeBB after the Reddit ban, but those who did were more toxic. Both findings suggest radicalization is not primarily platform-driven but individual-driven, which has implications for how we design moderation interventions. Platform moderators should concentrate on the core small group propagating harmful content rather than banning entire accounts.

---

**C. Thi Nguyen — "Echo Chambers and Epistemic Bubbles"**

Epistemic bubble: you simply don't encounter other viewpoints because the algorithm never surfaces them. Echo chamber: you actively distrust outside sources and dismiss them as biased or fake. Much harder to break. Extremist forums are echo chambers, not just epistemic bubbles. Users don't lack exposure to alternative views, they actively reject them. That's why deplatforming doesn't work: you can ban the platform but you can't undo the distrust.

---

**Baumgartner et al. — "Pushshift Reddit Dataset"**

Pushshift is a Reddit archive containing posts from 2005 to 2019, with interactive Slack bots and built-in graph tools. Useful for Reddit-specific data needs. Stopped updating after 2023 due to Reddit API changes. Contains only Reddit data, no other platforms.

---

**Vaswani et al. — "Attention Is All You Need"**

Key contribution: attention mechanism processes entire sentences simultaneously rather than word by word as in RNN-based models. Faster to train than RNNs because GPUs can be used much more efficiently. Connects to my use of DistilBERT, which is a transformer model pre-trained on Wikipedia data and fine-tuned for my classification task.

---

## October 2026


**Chinn et al. — "How Science Influencers Polarize Supportive and Skeptical Communities Around Politicized Science: A Cross-Platform and Over-Time Comparison"**

Science influencers create in-group vs out-group divisions to hook viewers and build community loyalty, using us-vs-them language similar to what I observe in extremist forums. Connects to my finding that politically motivated forums use economic shocks to intensify out-group scapegoating. Both studies show how group identity shapes online behavior around external stimuli.

---

**Golbeck et al. — "Why I Took the Blackpill": A Thematic Analysis of the Radicalization Process in Incel Communities**
How people get drawn into incel communities. Helps understand what lexicons are used more commonly and what events affect them.

---

**Ali et al. — "Understanding the Effect of Deplatforming on Social Networks"**
Uses username matching (string matching and lexicon of old posts compared to new posts) to track user migration across platforms. A methodology that would greatly help address a limitation in my own work.

---

**Beimann et al. — POLAR**
Works on polarization detection across multiple cultures, languages, and events — a good marker for my proactive moderation paper. Also mentions construct instability. Finds that LLMs perform better than BERT for polarization detection.

---

**Davidson et al. — "Automatic Hate Speech Detection"**
Provides lexicons commonly used in hate speech datasets and grapples with the ambiguity of social constructs. Already using their benchmark to track the Hate Activity Index.

---

**Rajpurkar et al. — "Know What You Don't Know"**
Works on reading comprehension by asking LLMs unanswerable questions and observing how they respond. Connects to my reference-free evaluation idea — that systems should know their own limits rather than producing confident wrong answers.

---

**Bolukbasi et al. “Man is to Computer Programmer as Woman is to Homemaker? Debiasing Word Embeddings”**
Word embeddings encode gender bias as a direction in vector space that can be identified and removed. I don’t have a concrete plan yet, but I can see this geometric approach applied to construct instability: mapping where “economic grievance” sits in embedding space across communities and measuring the distance between those positions.

---

**Sap et al. “The Risk of Racial Bias in Hate Speech Detection”**
Annotators flag African American English at higher rates as hate speech, but when told the speaker is Black, bias decreases. This means demographic context changes annotation behavior, which makes crowd-sourced labels unreliable by default. Motivates reference-free evaluation frameworks that don’t depend on annotator identity signals.

---

**Waseem et al. “Are You a Racist or Am I Seeing Things? Annotator Influence on Hate Speech Detection on Twitter”**
Even experienced annotators disagree significantly on hate speech labels. Annotation quality varies by annotator background, not just expertise level. Connects directly to my construct instability finding: if humans can’t agree on the definition, classifiers trained on their labels inherit that disagreement.

---

**Leonardelli et al. "Agreeing to Disagree: Annotating Offensive Language Datasets with Annotators' Disagreement"**
Thorough annotation process that sets a gold standard for annotation practices. They show how difficult it is for language models to label ambiguous data, but argue that disagreement should be taken as a signal for more information, not discarded. Directly supports my argument that uncertainty in construct labeling is meaningful and should be preserved.

---

**Blodgett et al. "Language (Technology) is Power: A Critical Survey of 'Bias' in NLP"**
Provides a framework for validating bias claims and building inclusive NLP systems. Useful for grounding reference-free evaluation frameworks in principled criteria for what counts as bias and who gets to define it.

---

**Obermeyer et al. "Dissecting Racial Bias in an Algorithm Used to Manage the Health of Populations"**
A proxy variable encodes structural bias even when race is excluded from the model. The same argument applies to hate speech classifiers: training labels encode who gets to define harm, which is itself a structural choice. The construct looks neutral but the measurement isn't.

---

## November 2026

**Cronbach & Meehl"Construct validity in psychological tests"**
Argues that measurement is invalid when no criterion or accepted universe of content fully defines the construct being measured.  Foundational for understanding why contested constructs like hate speech resist standard evaluation.

---

**Kulkarni et al. "Statistically significant detection of linguistic change"**
Introduces a method for detecting diachronic semantic shift using SGNS embeddings trained per time period, with cosine distance and z-score thresholding for statistical significance.

---

**Mikolov et al. "Distributed representations of words and phrases and their compositionality"**
Introduces Skip-gram with Negative Sampling (SGNS). Trains static word vectors from co-occurrence patterns one vector per word type.

---

**Hovy et al. "The Social Impact of Natural Language Processing"**
They discuss the ethical considerations while building NLP tools. They highlight some ways in which NLP can introduce bias, overgeneralization and some solutions for it. Worth considering while building NLP systems to not introduce more such bias into the system.

---

**Sap et al. “Social Bias Frames: Reasoning about Social and Power Implications of Language”**
Discusses the unstated meanings in a post, but they treat the construct itself to be stable. 

---

**Dubbosarsky et al. “Outta Control: Laws of Semantic Change and Inherent Biases in Word Representation Models”**
Challenges Hamilton et al.’s finding that frequent words change more slowly, showing such patterns can reflect the embedding method rather than real language change. This connects to my own finding on “poor” and the fact that I need to use frequency-matched control to dig deeper into the usage of the term in treatment and control data.

---

**Gonen et al. "Simple, Interpretable and Stable Method for Detecting Words with Usage Change across Corpora**
Interesting study that uses nearest neighbors framework to understand the context in which certain words are used. This looks like better methodological choice than orthogonal procrustes, esp for communities.

---

**Danescu-Niculescu-Mizil et al. "No Country for Old Members: User Lifecycle and Linguistic Change in Online Communities"**
Discusses the interplay of languages and members of a Beer Review platform and how member linguistics change from when the enter the platform to when they exit it. A study that I can use to analyse user behavior for external events

---

**Zhang et al. "Community Identity and User Engagement in a Multi-Community Landscape"**
They discuss how language used by communities are temporally dynamic and distinctive. Uses data from multiple generic subreddits like cooking, naruto, babybumps, seahawks. they use snapshot language models to learn semantics for a particular time and build their own typology. Limitation is they treat community identity as a static property and they consider only 2 ways to build this identity.

---

## December 2026

**Lazer et al. "Computational Social Science"**
They encourage more research in social science, some challenges and some uses.

---

**Mamie et al. "Are Anti-Feminist Communities Gateways to the Far Right? Evidence from Reddit and YouTube"**
Discuss the overlap between MGTOW, PUA, Incel communities that are anti-feminist and Alt-right communities. They use youtube and reddit data of both these communities. They do this analysis through user base similarity. Limitation is that they do not look at the cause for such migration which can be more interesting to learn why these migrations happen in the first place.

---

**Waseem et al. "Understanding Abuse:A Typology of Abusive Language Detection Subtasks"**
They discuss the nuances of defining abuse and how prior work has treated it inconsistently. They also provide some solutions for defining abuse in a social media setting.

---

**Zeynep Tufekci “Big Questions for Social Media Big Data: Representativeness, Validity and Other Methodological Pitfalls”.**
The paper talks about the challenges in social media analysis. Although a bit old, there are some points like understanding what the post refers to before labeling them, which can still be a challenge even with modern technological innovation

---

**Vosoughi et al. "The Spread of True and False News Online".**
This paper talks about the rate at which true and false news spreads online noting that false posts travel faster than truth and highlights some reasons for this behavior.

---

**Kramer et al. “Experimental evidence of massive-scale emotional contagion through social networks”.**
This paper discusses how people respond to positive vs. negative news in Facebook, how their network feed can make them happy/sad. But it is unclear if the users were informed of this research that they took part in, the paper does not clarify that.

---

**Basile et al. “We Need to Consider Disagreement in Evaluation”.**
This paper talks about the challenges of annotation disagreement in subjective tasks. But they consider this disagreement as valuable and obtain better results in training because of this inclusion. They also highlight that we need not consider “gold” labels as the truth. 

---

**Dixon et al. “Measuring and Mitigating Unintended Bias in Text Classification”**
This paper notes that models that rate comments as toxic, learn so from examples. So they write simple template sentences like “ I am a ___ person” and fill it with different identity terms. They check if the model’s toxicity scores change with terms. If they do, then it is biased. They add more non-toxic example sentences so that the model stops linking the identity terms to toxicity. 







