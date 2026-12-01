# Does Reddit display brain-like behaviors?
The data story can be accessed here: https://epfl-ada.github.io/ada-2025-project-merlot/

## Abstract

Our project models Reddit’s network as an analogy of the human central nervous system, trying to explore the structural and functional dynamics across communities. Subreddit categories are represented as brain regions with links between subreddits forming the structural network. Inspired by functional networks in neuroscience we derived temporal connection between the subreddits thematics and locations in the human brain. This approach allows us to explore the functional roles of the analogous neurons (subreddits) and analyse functional timeseries. We also explore the separate “brain circuits” involved in producing positive and negative sentiment on Reddit. Equipped with a neuroscience mindset, this unconventional approach allows us a novel lens for the way human relationships function online.


## Methods - Research questions
1. General initial idea: "Does Reddit display brain-like behaviours? In other words, can we model the subreddit network as a central nervous system network?" <br>
Our analogy is simple:
    - 1 neuron = 1 subreddit
    - 1 subreddit hyperlink = 1 action potential firing between neurons
    - functional connection = correlated LIWC activity
    - structural connection = hyperlink

2. How can we locate our subreddits into a brain? <br>
    - In biological neural systems, the spatial organization of neurons is closely related to the type of information they process. To pursue a similar organization in the Reddit network, we needed to assign functional categories to individual subreddits. 
    - To achieve this, we merged the original Reddit hyperlink dataset with an external dataset providing category labels (see Proposed additional datasets, #1 below). This integration required discarding approximately 97% of the initial dataset, as category information was only available for a subset of subreddits. However, the remaining ~3% of the data was thoroughly analyzed and shown to be representative of the global network, allowing us to reliably investigate brain-inspired organizational principles within Reddit.

3. Structural Network Analysis
    - Model subreddits as nodes and place them based on their main category, hyperlinks as directed edges.
    - Track structural evolution over time to detect reorganization

4. Perturbation Analysis
    - Simulate removal (ban) of central subreddits.
    - Analyze structural, functional, and emotional network changes post-removal.

5. Functional Network Construction
    - Construct time series for each subreddit.
    - Compute temporal correlations between subreddits, between categories and between positive/negative sentiment networks to infer functional connectivity

## Visualization

- Brain-inspired layouts for subreddit categories.
- Time series plots for functional connectivity evolution.
- Network diagrams with excitatory/inhibitory edges color-coded.


## Proposed additional datasets

1. It is difficult to determine the community topics based on the subreddit names alone. Therefore, we use a categorization dataset at the following link to improve data story interpretability: https://www.kaggle.com/datasets/morganoneka/subreddit-categorization?resource=download.
   
2. Using the complementary Subreddit Embeddings dataset, we treat subreddits with similar embeddings as analogous to neurons that are close together: https://snap.stanford.edu/data/web-RedditEmbeddings.html


## Organization within the team
### Emanuele
1. We will select a subset of the 90+ features to represent the brain subnetworks we are investigating. Features for temporal analysis must have real brain counterparts (e.g., attention, emotion). This will let us track symbiotic feature evolution across subreddits and identify functional networks: subreddits that co-evolve on a feature without being structurally linked by hyperlinks. These will act as a proxy for functional, rather than structural, connectivity.

2. Our preliminary analysis shows only 69 subreddits have sufficient data to build a complete time series with monthly resolution. One potential approach is data imputation, but restricted to subreddits that already have over 90% of the required data points (requiring minimal imputation). An alternative, which needs further analysis, is to set a temporal threshold and include all subreddits that have complete data up to that specific point in time.

3. We will analyze the 69+ time series in two domains:
Time Domain: To see how they align moment-to-moment.
Frequency Domain: To identify shared underlying cycles or "rhythms."

### Valentina
1. Initial preprocessing of the original Reddit dataset
2. Merge with the external categorization dataset (see Proposed additional datasets, #1 below) to assign functional labels to subreddits.
3. Perform network analyses on the curated subset to be sure that it sould be representative of teh original dataset
4. Link the assigned subreddit categories to corresponding locations in the brain using a neuroanatomical atlas.
5. Begin sentiment analysis to examine how subreddits of different categories interact with each other, as well as the nature of interactions within the same category.

### Joana
1. Created visual for categorise in MNI brain template. Concepts are localised in the human brain in Huth, Alexander G et al. (2016).
2. Create a dataset with subreddit that were banned during 2015.
3. Neuroplasticity study after subreddits bans. Test if the subreddit network significantly changed after subreddits were banned? Check what happened to subreddits that usually interacted with these subreddits. 
4. Brain 3D visualisations for website

### Lisa
1. Create node map for visualizing positive and negative sentiment relationships between source categories (binary and heatmap colour coding for sentiment, thickness colour coding for hyperlink number)
2. Visualize and analyze effect of category embedding distances on positive sentiment proportion
3. Split dataset into positive and negative networks, identify hub categories and perform targeted removal to see change in connectivity

### Daniela
1. Develop the full frontend for the interactive website using 3D WebGL and Plotly to visualize subreddit networks mapped onto brain regions.
2. Build and connect backend endpoints to serve processed subreddit, sentiment, and temporal data to the frontend.
3. Integrate the subreddit categorization and time series datasets into a clean, usable format for real-time exploration on the website.
Enhance user interaction on the platform (hover, click, filter) to reveal labels, categories, and functional dynamics.
4. Ensure that the visual and functional aspects of the platform reflect key neuroscience analogies (sensory vs motor nodes, neuroplasticity).



