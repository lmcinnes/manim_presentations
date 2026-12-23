"""Speaker notes, one list per scene, in slide order (index 0 is the scene's first slide).

ReviewSlide attaches NOTES[scene][i] to the i-th slide of that scene and warns if the
counts disagree, so adding or removing a slide means adding or removing an entry here.
Notes are short first-person reminders.
"""

NOTES = {
    # ------------------------------------------------------------------ 1. Opening
    "Opening": [
        # 0. Title
        """- Beyond the Map: where Toponymy is heading.
- Arc: the problem and Toponymy, taking it to cyber data, the architecture that came out of that, what it enables (search, agents), and where it goes next.
- Through line: Toponymy began as signposts on a map; it is growing into an enrichment tool for collections of data.""",
        # 1. How do we know what questions are worth asking?
        """- Search finds a relevant passage, but it needs a question. A new collection doesn't come with one.
- If I handed you a large collection, what would you type into the search box?
- The grey map is real: 18,170 posts from 20 Newsgroups, with no labels yet. We come back to it at the end.
- That is the problem: how do we know what questions are worth asking?""",
        # 2. Divider
        """Section 1: Making Collections Legible. A quick tour of how Toponymy works.""",
    ],
    # ------------------------------------------------------------------ 2. Legible
    "Legible": [
        # 0. More material than we can read
        """- Start with the person, not the algorithm.
- Files keep arriving until someone is facing more material than they can read.""",
        # 1. Similarity gives us a starting point
        """- Real data from here on: 20 Newsgroups, 18,170 posts from the early 1990s.
- Each post becomes a point that captures its meaning; similar meaning sits close together.
- The files land on real posts' positions, then the whole collection fills in.""",
        # 2. Groups are not yet an explanation
        """- Clustering finds the groups (coloured), but a group of dots doesn't say what it is.
- Pause here.""",
        # 3. Choose evidence that characterizes each group
        """- Zoom into one real group: the 794 posts Toponymy calls space exploration and astronomy.
- Select evidence that characterizes the group: representative posts (the gold rings, chosen by Toponymy) and keyphrases.
- Higher up the hierarchy, also a sample of the subtopic names already given.
- The model sees the selected evidence, not the whole collection.""",
        # 4. Spread the evidence across the group
        """- How we choose evidence matters: random, most central, up to facility location (submodular selection).
- First the six most central posts: they bunch in the middle and leave the edges uncovered. Then Toponymy's actual facility-location picks.
- Facility location picks the few items that best represent everything else. Each document is covered by its nearest chosen exemplar, and the formula adds up how well.
- Each new pick must cover what the others miss, so the picks spread out.
- Builds on apricot (Jacob Schreiber).
- If asked: greedy selection of this kind has the classical (1 - 1/e) guarantee.""",
        # 5. Then extract other useful features
        """- Exemplars are one kind of evidence. We also extract other useful features for each cluster.
- Real keyphrases for this group (orbit, spacecraft, lunar, launch...) and the names of its subtopics (gamma ray bursts, the Hubble servicing mission, orbiting billboards).
- Hold this thought: for other kinds of data, the evidence is something else entirely, such as cluster statistics for cyber data.
- The language model gets all of them, not just the exemplars.""",
        # 6. Give the group a meaningful description
        """- A language model writes the name and summary from that evidence: here Cohere's command-a, through Toponymy.
- It describes what was selected.""",
        # 7. Start with the smallest, tightest groups
        """- Name all the smallest, tightest groups the same way: 198 base topics in this collection.
- They're the easiest to name well.""",
        # 8. Then walk upward: new samples, names from below
        """- Walk upward through the real layers: 198, 57, 19, then 7 topics. At each layer, sample afresh and reuse the names from below.
- Names flow upward, so it's a hierarchy, not one flat partition. The outlines are the seven top-level topics.""",
        # 9. A broad overview. A specific place to look.
        """- Real data: 20 Newsgroups, mapped and named by Toponymy, map made with DataMapPlot.
- The map is the overview; the topic tree on the left takes you to a specific place, for example Computer Hardware.
- Point out hockey and baseball; they come back in the search section.""",
        # 10. Toponymy began as signposts on a map
        """- That is where Toponymy started: signposts on a map.
- The map was the product.""",
        # 11. It is becoming enrichment for a whole collection
        """- The direction now: it is becoming enrichment for a whole collection.
- Names, summaries, evidence, a hierarchy, search: all data attached to the collection. A glimpse of each; we come back to all of them.""",
        # 12. names
        """- Names: the signposts we just built.""",
        # 13. summaries
        """- Summaries: a sentence or two on what a topic is about, for triage. More on these in Beyond the Map.""",
        # 14. evidence
        """- Evidence: the real documents behind each topic, chosen to cover it. Here, a post behind the sports topic.""",
        # 15. hierarchy
        """- Hierarchy: topics nest. Sports splits into hockey coverage, baseball and NHL management. Hockey and baseball come back in the search section.""",
        # 16. search
        """- Search: ask for "cheap launches to the Moon" and land on a topic, not just a document. We'll see this properly later.
- Next: what happened when we tried this on cyber data.""",
        # 12. Divider
        """Section 2: Taking It to Cyber Data.""",
    ],
    # ------------------------------------------------------------------ 3. Cyber
    "Cyber": [
        # 0. We wanted this for cyber data
        """- Toponymy began with text. Cyber work needs the same thing for other kinds of object.
- Documents, software projects, network records.
- Cyber data is mostly not prose.""",
        # 1. What a cyber collection looks like
        """- Real, public data: the flaws.cloud CloudTrail logs, released anonymized by Summit Route. 1.94 million AWS API calls from 2017 to 2020, mostly people attacking a deliberately vulnerable training account.
- Each row is one API call: who, what, from which tool, and whether it failed.
- One row on its own says very little.""",
        # 2. Group calls into sessions, then map them
        """- So we group calls into sessions: one source address and user agent, no gap over 30 minutes. 9,739 sessions with at least three calls.
- Each session becomes a short description of what it did, embedded and mapped. On the right, one real session.
- How the description is built, by hand: count the calls and the minutes; take the main identity (e.g. IAMUser backup); reduce the raw user-agent string to a tool family and OS (aws-cli on linux, boto3, a browser); count regions; list the six most common calls with counts; give the share of calls that failed and the three most common error codes.
- All of that goes into one templated sentence. That sentence is embedded with an off-the-shelf sentence model (all-mpnet-base-v2) and laid out with UMAP.
- The domain choices did the work: what counts as one session, and which facts go in the sentence. Single events, embedded directly, gave a featureless cloud.
- Clusters appear. Same question as before: what should each be called?""",
        # 3. Toponymy can name them
        """- Toponymy, unchanged, sampling sessions and naming clusters: snapshot probing, S3 enumeration with access errors, IAM reconnaissance, failed instance launches.
- These line up with the levels of the training game: public buckets, the backup user's snapshots, the Level 6 IAM user.
- The language model only ever saw the session sentences: exemplar sessions, written up as text.""",
        # 4. The evidence is statistics
        """- One cluster: S3 enumeration with access errors. Sessions, calls, failure rate, the most common calls.
- The keyphrases Toponymy pulled from the text (in red) are junk: phrase extraction doesn't suit logs.
- That is the lesson: for logs, the evidence is statistics. Here I computed them by hand, after clustering, by pooling the per-session facts within the topic; that is exactly what a cyber annotator should do.
- We tested it: adding those statistics to the naming prompt left the names no better at picking out their cluster, but made the summaries more concrete. Statistics we already put into the text don't improve names; the gain should come from evidence the text can't carry.
- Then we tried evidence from the raw logs that the text never carried: credentials, targets, pacing, what the same address did before and after. Names barely moved; summaries got richer. To sharpen names, that evidence has to shape the map itself.""",
        # 5. The map follows the attack's stages
        """- Same map, coloured by something it never used: which stage of the flaws.cloud game each session reached, worked out from the raw logs. Level 3 leaks the backup user's keys; Level 4's public snapshot gets copied into other accounts; Level 5 steals the instance role; Level 6 hands out the Level6 user's keys.
- The stages sit in their own regions. And each one splits into distinct behaviours: the Level 3 keys appear in 14 mid-level topics (snapshot hunting, Kali reconnaissance, failing Windows EC2 calls), the Level 6 keys in 17, including IAM, API Gateway and Lambda reconnaissance, which is the Level 6 task.
- Honest caveat: each session's sentence names its identity, so the stage is partly visible to the map. The point is not that the map rediscovers the credential; it is that the map shows what people did with it.
- Sources: Summit Route's notes on the dataset name the backup and Level6 users and the flaws role; the logs confirm each credential's calls match its level.""",
        # 6. UMAP 0.6: the same sessions, a better map
        """- An aside on the map itself: UMAP 0.6 came out recently. Same 9,739 sessions, same sentence vectors, same n_neighbors and min_dist; only the layout changes.
- Colours are the topics you've just seen. Watch them hold together as the map settles into its new shape.
- What improved, measured on this data: a fit takes 2 s instead of about 25 s; 55% of each session's 15 nearest neighbours survive into the map, up from 52%; and the far-flung islands are gone, so the map uses its space.
- Seeded runs are now reproducible and still use every core (8 s here). A seeded 0.5 run was single-threaded.
- Why: a new recursive initialisation (UMAP lays out a coarsened graph, then refines it level by level) replaces spectral or PCA starts; new Adam and momentum optimisers with hard-negative sampling; and faster neighbour search with the latest PyNNDescent.
- The new optimisers handle much higher repulsion strengths; we used 16, which is what tightens the neighbourhoods.
- Opt in with compatibility_layout=False; it's expected to become the default in a future release.
- At scale the difference is dramatic: 3 million arXiv papers in under 5 minutes, before 0.5 has even found its neighbours.""",
        # 7. Two maps of the same sessions
        """- Now a different question: what if we represent the sessions differently?
- From here on every map uses the same UMAP settings (n_neighbors 50, min_dist 0.1, default repulsion), so differences come from the representation, not the layout. This sentence map is slightly different from the last slide's for that reason.
- This map: each session's one-sentence description, embedded by a sentence model. Toponymy, command-a: nine broad topics, in front.
- The faint names belong to a second map: counts of what each session actually did (calls, errors, identities, client tool, OS), information-weighted, compared with Hellinger distance. A multinomial over counts, no language model in the representation.
- The second map's UMAP started from this one, so what moves is a difference in grouping, not layout noise.""",
        # 8. Morph into the counts map
        """- Each session slides in a straight line to its place in the counts map; colours stay with the sentence topics.
- The counts names lean on identity and client (the backup user, Darwin EC2 snapshot reconnaissance), because those are explicit facts in the counts.
- Judged by Jev, a cheap classification model we'll meet properly in the naming-evaluation section, the two maps are level: it places about 60% of sessions in the right broad topic from the names and summaries alone, for both (three runs of each, same 1,000 sessions).
- The weakness is in the representation: counting exact facts treats ListBuckets and GetBucketAcl as unrelated as S3 and Lambda. 31% of session pairs share no facts at all, so they're all equally far apart, and the map can't say how its groups relate.
- Coarser facts (service, verb, error family) helped only a little.""",
        # 9. Counts -> Wasserstein
        """- The fix: compare facts through an embedding of the facts themselves. Facts that occur near each other in sessions' logs (ListBuckets with GetBucketAcl, DescribeSnapshots with CreateVolume) get nearby vectors; then each session is a distribution over its facts, and Wasserstein (optimal transport) distance compares distributions using those vectors.
- Built with vectorizers: TokenCooccurrenceVectorizer for the fact embedding, WassersteinVectorizer (linear optimal transport) for the session vectors. Same facts as the counts map; nothing new added.
- How well the map keeps the distances between groups goes from 0.32 to 0.61 (the sentence map: 0.41): groups far apart in the data now sit far apart on the map. And it breaks into fewer separate islands, 24 against 31. Same UMAP settings, three runs each.""",
        # 10. Sentence map against Wasserstein
        """- So skip the counts map and compare the two we'd actually choose between: the sentence description and Wasserstein over what the sessions did.
- Back to the sentence map, its names in front, Wasserstein's faint.""",
        # 11. Morph sentence -> Wasserstein
        """- The same sessions, regrouped by behaviour rather than description.
- The evaluation game we'll see later, in the naming-evaluation section, run on single sessions: given one session and the broad topics' names and summaries, which topic is it in? Jev, 1,000 sessions, three independent runs of each map, identical UMAP settings.
- Asked topic by topic, it's a tie: about 60% placed correctly for both.
- Made to commit to one topic or none, Jev gets 72% right with the Wasserstein names against 55% with the sentence names: the Wasserstein topics are more clearly distinct.
- It breaks into far fewer separate islands (24 against 59) and keeps the distances between groups better (0.61 against 0.41).
- If asked about stability: rebuilt from different random starts, all three maps give about equally consistent topics at the finest layer (adjusted mutual information about 0.9, unclustered sessions counted as isolated clusters). Counts is a little less consistent; Wasserstein at most slightly ahead at broader layers. An earlier, bigger stability gap came from dropping unclustered sessions.
- Honest summary: Wasserstein gives a better-connected map with more distinct topics; it doesn't make each session easier to place. An earlier comparison showed a much bigger win, but its maps used different UMAP settings; with matched settings most of that gap went away.
- The namer and judge read the same session sentences in both cases, which if anything favours the sentence map.""",
        # 12. Same recipe, different logs: SSH honeypots
        """- An aside, to show the workflow travels. Different logs: what attackers type after logging in to SSH honeypots. The CyberLab honeynet, Cowrie honeypots on about 50 servers in 2019-20, packaged by the LogPrécis project; 20,000 distinct sessions.
- Most of it is bots replaying one script with fresh random file names, passwords and addresses. So the hand-crafted step here is different: blank out random-looking names, IP addresses and numbers so that copies of one script read the same.
- The rest is the usual pipeline. SentencePiece learns a vocabulary from the commands; piece n-grams are information-weighted; UMAP maps the sparse matrix directly (no SVD step needed with the new pynndescent); Toponymy names the clusters.
- One sentence of domain guidance in the naming prompt: when sessions share a distinctive credential pattern, username, file path or download source, put it in the name. So names say what separates bot variants: "Admin p@ pattern reconnaissance", "Automated root password dictionary attack".
- It runs on a CPU in about a minute to the map; a sentence-transformer gave the same clustering quality but took twenty minutes without a GPU.""",
        # 6. Does it hold up?
        """- Checks against something the pipeline never saw: LogPrécis, a separate model that tags each command with a MITRE tactic. These are another model's predictions, not ground truth.
- The colours are LogPrécis's tactic paths: warm for Discovery then Persistence, darker for shorter paths; blue for Discovery then Defense Evasion. The map was built and named without them, yet regions come out in one colour.
- 74% of a session's nearest neighbours share its tactic sequence, against 31% by chance; each broad topic is 85-99% a single tactic set.
- Why blanking matters: with the randomness left in, 52% of sessions were left unclustered; blanked, 28%, with tactic agreement unchanged. More of the data lands in coherent clusters.
- The names: they're OK, but they don't look great. Many say "which bot variant" more than "what the attacker wanted". We'll come back to whether that impression holds up when we get to evaluation.
- If asked about bots: sessions whose blanked script recurs 100+ times are 96% clustered; scripts seen once are 55% left out. That definition is our proxy, not a label in the data.""",
        # 7. That turned out to be hard
        """- Honest account: getting there was hard, and the difficulty shaped the design. The sessions and statistics were hand-built for this talk.
- 1: the objects are not prose, so there is no text to quote as evidence.
- 2: the useful evidence is different: statistics and attributes, not exemplar sentences.
- 3: the pipeline was too tangled to extend; every new kind of evidence meant touching everything.""",
        # 8. The old design was tangled
        """- This is the diagram from the STAMP work: shared mutable state, ambiguous ownership, an all-in-one fit lifecycle, no pause before the language model.
- Credit the diagram to Agustin Pabon.
- Takeaway: new kinds of data were too hard to add.""",
        # 9. So we stepped back, and asked what it needs
        """- We stopped patching and listed what an extensible framework needs.
- Many kinds of object. New analyses without a rewrite. Every step inspectable.
- And room for what comes next: updates, temporal data, partial fits.""",
        # 10. Divider
        """Section 3: An Extensible Architecture.""",
    ],
    # ------------------------------------------------------------------ 4. Architecture
    "Architecture": [
        # 0. The idea: annotate the tree
        """- The idea: the cluster tree is the skeleton, and everything we compute is an annotation on its nodes.
- A name is an annotation. So is a summary, a keyphrase list, a statistic.
- The tree gives each annotation a place to live.""",
        # 1. A store of named annotations
        """- An annotation store holds one named annotation per node. Each column is one node of the tree drawn above it: three parents, each over its two leaves.
- The Executor fills it bottom-up: every annotation on the leaves first, then the parents, which can read what their children produced.
- Each annotation is computed, not computed yet, or failed. Here no summary has been asked for yet, and one leaf's port-entropy statistic failed; everything else still stands. Partial results are normal.
- Every result is named, inspectable and reusable.""",
        # 2. An annotator declares what it reads and writes
        """- An annotator is a small component: it declares what it reads from the store and what it writes back.
- Exemplar selection reads the cluster's objects and writes exemplars.
- No base class needed.""",
        # 3. What an annotator can read
        """- Three kinds of input: the node itself, its descendants, or several nodes together.
- That covers per-cluster evidence, evidence built from subtopics, and comparisons between siblings.""",
        # 4. New evidence is a new class
        """- The point for cyber: a new focused annotation is one new class.
- Illustrative example: a port-entropy statistic. Write it, add it to the annotators list.
- Nothing else in the library changes.""",
        # 5. The Executor runs annotators over the tree
        """- The Executor does the work: gather the inputs for each unit, call the annotator, write the outputs to the store.
- A failure is recorded and the run carries on.
- Units run layer by layer, bottom-up, so a parent can read what its children produced.""",
        # 6. Dependencies form a graph
        """- Because each annotator declares inputs and outputs, the dependencies form a graph, and the Executor can treat it as one.
- Name and summary both read the evidence annotations; the summary doesn't depend on the name.
- Gold is the illustrative cyber annotator, port entropy per cluster: the one you would write yourself.
- Be precise: today annotators run in list order. The graph is what allows smarter scheduling later.""",
        # 7. Putting it together
        """- The new architecture in one picture; compare it with the tangled one.
- Annotators (top right) form a small graph; each reads from the store and writes annotations back.
- The Executor (centre) runs them, filling in the Annotation Store.
- For language-model steps, it builds prompts from templates plus the stored annotations, sends them to the LLM, and files the names, summaries and explanations back in the store.
- The LLM is one component among several, not the whole pipeline.""",
        # 8. Why these choices matter
        """- Plain classes: new evidence is one new class.
- Named annotations: every step is inspectable and reusable.
- Declared inputs and outputs: an explicit dependency graph.
- Per-node results and failures: partial results and selective reruns.""",
        # 9. This is what makes the next steps possible
        """- Why this matters beyond cyber: a partial fit or a temporal update needs to know what changed and recompute only that.
- With results stored per node and dependencies declared, that becomes possible.
- This is design direction, not something I will claim is finished.""",
        # 10. Where this stands
        """- In place: the annotation store, the Executor and the exemplar annotators.
- In progress: keyphrase annotators, subtopic annotators, naming and summaries.
- Next: partial fits, incremental updates, temporal data.
- Check status against the branch before presenting.""",
        # 11. Divider
        """Section 4: Beyond the Map. What the architecture lets us build.""",
    ],
    # ------------------------------------------------------------------ 5. Beyond
    "Beyond": [
        # 0. Names are only the start
        """- A real topic from the 20 Newsgroups run: 72 posts about orbiting billboards.
- A topic starts with a name, large and alone.""",
        # 1. A summary adds context
        """A summary adds context a label can't. Motivated by giving retrieval and agent workflows more to work with.""",
        # 2. An explanation adds detail
        """- An explanation adds detail: why this group is a group (light pollution, commercialisation of space, the ethics).
- All three were written by the language model from the selected evidence.""",
        # 3. Each one is just another annotation
        """- Each of these is just another annotation on the node.
- The real annotations on this node: name, summary, explanation, keyphrases, exemplars, size; the empty last row is any annotation you add.
- That is the enrichment idea in one picture.""",
        # 4. A tree with text on every node
        """- A real topic tree: Toponymy run on 20 Newsgroups. The query was matched against every topic's name, summary and keyphrases.
- With text on every node, the whole tree becomes searchable.
- A query can land on a broad topic, not just a fine-grained one: "cheap launches to the Moon" lights up the space topic through two of its subtopics, reusable launchers and lunar base economics.
- A nearest-neighbour list can't show that the hits span several subtopics of one theme; an annotated tree can.
- Gold marks the hit nodes and the edges joining adjacent hit nodes.""",
        # 5. Sometimes the hierarchy is the product
        """- Sometimes the map isn't the goal.
- The same 20 Newsgroups hierarchy as an index: top topics with sizes, and their largest subtopics.
- One project uses exactly this to organize a collection of papers.
- Not a map: an index you drill into.""",
        # 6. Divider
        """Section 5: Are the Names Any Good?""",
    ],
    # ------------------------------------------------------------------ 6. ThematicSearch
    "ThematicSearch": [
        # 0. Kaleb Ruscitti
        """- Thematic Search is Kaleb Ruscitti's package for querying a topic hierarchy.
- The figure is from his documentation: the entry points, each returning one of three query types.
- The rest of this section is built from those moves.""",
        # 1. Find something similar is one question
        """- Real data from here on: the 20 Newsgroups map, Toponymy's topics, real queries.
- Find something similar is one question: semantic search for "ice hockey playoffs" returns the nearest posts, the red points.
- Two of the nearest posts on the right: playoff scores. A useful entry point, and the hockey thread carries into the next slides.""",
        # 2. What belongs to this topic is another
        """- What belongs to this topic is another question. Membership and proximity answer different questions.
- If asked: selecting a science topic returns 3,804 posts; a keyword search for science returns 251.""",
        # 3. We can also go in the other direction
        """We can also go the other way: given these documents, what theme connects them?""",
        # 4. Hockey and baseball have a common theme
        """Hockey and baseball documents share the theme sports.""",
        # 5. One outlier should not erase that theme
        """- One outlier shouldn't erase the theme.
- Add a car document: the strict common ancestor rises to recreation, but the theme stays sports.""",
        # 6. What is distinctive about this selection
        """- What is distinctive about this selection? Ten documents: five hockey, four baseball, one car.
- For every topic: p is how strongly the selected documents belong to it; q is how strongly the whole corpus does.
- Distinctive means heavily covered by the selection and rare in the corpus.
- Score = p log(p/q): one term of the KL divergence between the selection and the corpus.
- Memberships are an input to Thematic Search: 0 or 1 for fixed categories, graded for soft assignments.
- It isn't a cosine distance or an outlier score; embeddings don't enter it.""",
        # 7. Score every topic, keep the highest
        """- Score every topic and keep the highest.
- Recreation covers all ten but is common in the corpus: 1.56. Sports covers nine and is half as common: 1.93, so it wins.
- A strict common ancestor must cover the car (recreation, or the root). The score averages, so one car moves p only from 1.0 to 0.9.
- That's the robustness to outliers.""",
        # 8. Any hierarchy will do: supplied
        """- None of this depends on how the hierarchy was built.
- First the map coloured by the 20 hand-assigned newsgroups.""",
        # 9. Any hierarchy will do: learned
        """- Now the same points coloured by Toponymy's learned topics; grey points are not in any topic at this level.
- The queries only need a hierarchy and the memberships in it, so they run on either.
- So why use the hierarchy rather than just semantic search?""",
        # 10. Close in meaning is not the same as in the topic (20NG)
        """- A query that crosses topics: "cheap launches to the Moon". The outline is Toponymy's space topic. (Hockey neighbours mostly stay inside sports; this one shows the gap.)
- Grow the neighbour list: the nearest 100 are 96% inside the topic, 500 are 59%, 1,000 are 39%, 2,500 only 22%.
- Neighbours keep spreading across the map; reading as much as the topic holds would spend the reading budget elsewhere.
- Membership answers "what belongs to this topic"; proximity does not.""",
        # 11. Many ways in. One hierarchy.
        """- Several ways into the same hierarchy.
- Semantic search on topic descriptions lands directly on a topic; keyword search does too, and then I can move up or down the tree. These rely on topics carrying text annotations.
- The third is Kaleb's path: search documents, find the theme that connects the hits, explore that theme's contents.
- Annotated topics let a search land directly in the tree.""",
        # 12. Queries move between documents and topics
        """- Kaleb's diagram of query results and the moves between them. Read it left to right.
- SampleQuery: a set of documents. TopicQuery: a set of topics. FuzzyQuery: the whole document-by-topic membership table, zeroed outside your selection.
- to_fuzzy restricts the table to a selection. samples and topics read documents or topics back out. theme jumps from documents to the most distinctive topic (the score).
- Everything goes through the same table, so moves chain: search, theme, expand, filter, back to topics.
- Each arrow is one move; an investigation chains many.

If asked for the math (Heyting algebra):
- Membership strengths in [0,1] are truth values in a Heyting algebra: and is min, or is max, and not a means a implies 0.
- Not a is 1 only where the strength is exactly 0; not-not a is 1 wherever it's above 0.
- Unlike a Boolean algebra, a or not a needn't be 1: hockey at 0.8 gives hockey-or-not-hockey of 0.8. Not hockey means not at all in hockey.
- Example: hockey 0.8, baseball 0.3. And is 0.3, or is 0.8.
- The tree: a parent's strength is at least its child's, so hockey implies sports is fully true.
- samples and topics take a maximum (a join): in some topic from the selection. The source calls restricting through the tree a colimit.
- At a threshold, and and or reduce to ordinary set intersection and union.
- The package documentation calls these data migration queries.""",
        # 13. Divider
        """Section 7: Agentic Toponymy. Search is one tool; what about agents using these tools?""",
    ],
    # ------------------------------------------------------------------ 7. Agentic
    "Agentic": [
        # 0. Ask. Discover. Monitor. Explore.
        """- Four ways people work with a collection. We used to say three; monitoring turned out to deserve its own place in an analyst's workflow.
- Left to right, how precise the question is. Ask: a specific question that needs an answer. Explore: no precise question yet, just what to investigate.
- In the middle, standing interests. Discover: what's new that I'd care about? Monitor: topics I already know about; tell me when they change.""",
        # 1. One mode prompts a move in another
        """- An example path: semantic search (ask), walk the tree, see the topic on the map, explore nearby topics (explore), track it with a discovery card (discover), alert when it changes (monitor).
- One mode prompts a move in another, and a new question starts the loop again.
- Question for the room: where does Thematic Search fit in this loop?""",
        # 2. Toponymy is built for humans. What would agents need?
        """- Open question. Today the outputs are built for people: titles as signposts, summaries for triage, explanations for deeper search.
- What would an agent need to navigate a collection?
- People navigate by signposts. Agents need enough detail to decide where to look.""",
        # 3. Serving agents is adding annotations
        """- Design direction, not built.
- Candidate annotations: a description that decides membership, contrastive explanations (not the neighbour), statistics an agent can query, a card for the whole collection, a fidelity score for each description.
- Many of these would fit as new annotators on the same machinery; some may need more. That is the payoff of the architecture.""",
        # 4. Divider
        """Section 8: Agents Put to the Test.""",
    ],
    # ------------------------------------------------------------------ 5b. Evaluation
    "Evaluation": [
        # 0. Evaluation teaser: the test, with the name
        """- We now have names and summaries on every topic. Are they any good? Evaluating topic names is new, and this is our first attempt; we'd like better ideas.
- The question: does a topic's name pick out its own documents? Take the orbiting billboards topic from earlier.
- A model sees only the name, and four groups of five posts it has never seen: one group from the topic, three from random other topics. These are the real groups from one trial; three posts of each are shown.
- It picked the right group. Chance is one in four.""",
        # 2. ...with the name and summary
        """- Same test, but the model gets the name and the summary. That's what Toponymy actually hands a reader, so it's the fairer test.
- If a summary helps a model find the right documents, it likely helps an analyst too.""",
        # 3. ...with the raw evidence
        """- Now replace the description with the raw evidence: five of the example posts the namer worked from (never among the posts in the groups).
- How well does the evidence itself pick out its group? If names fall far short of it, the loss is in the naming; if it is low too, the data is hard.
- A reference point, not a bound: the namer also saw keyphrases and subtopic names, and raw posts can be easier to match on surface wording than an abstraction.""",
        # 4. First results: names alone
        """- Every finest-level topic, two trials each, Cohere command-a as the judge. Random decoys.
- The whiskers are 95% intervals: resample the topics, rerun the arithmetic, 10,000 times. No extra model calls; it is cheap, so there is no excuse not to.
- Names alone: 94% on newsgroups, on par with the raw evidence. Cloud sessions 76% (67-84), raw evidence 95%. Honeypots 53% (45-62), raw evidence 77%.
- 20 Newsgroups is the calibration: these are names people already judge as good.""",
        # 5. First results: name and summary
        """- Add the summary: newsgroups 96%, cloud sessions 88% (81-93), honeypots 56% (47-65).
- The summary closes most of the CloudTrail gap: +12 points, interval 3 to 20. Terse log names, richer summaries.
- Elsewhere the gain is positive but within the noise; the intervals say so, and we should too.
- Honeypots confirm what we saw earlier: the names are OK, not great.""",
        # 6. Same names, stronger judge
        """- Cohere is the model we name with, and it is a modest one, so we are being conservative. An obvious critique: the namer is grading itself.
- Same names, same trials, judged by OpenAI GPT-5.5: every score goes up, the ranking stays the same. No sign of a model favouring its own names; the judge's reading ability dominates.
- Honeypots: with the stronger judge, example sessions are told apart 97% of the time (94-99), while name and summary reach 74% (65-83). The data separates; the descriptions don't yet. Plenty of room for better naming.
- Caveats, and where we want ideas: no human baseline yet; the raw-evidence score depends on which examples we pick; a fourth arm, GPT-5.5 as the namer too, would separate namer from judge.
- If asked about harder decoys (the nearest topics on the map under a different parent), Cohere judge: name + summary 82% on newsgroups (raw evidence 87%), 72% on CloudTrail (91%), 42% on honeypots (62%).""",
        # 7. Jev as judge
        """- Third judge: TypeSafe's Jev, a classification model rather than a chat model. Same trials, same three arms; it returns a probability for each of the four groups.
- Name + summary: newsgroups 99%, CloudTrail 90% (82-96), honeypots 61% (52-70). Close to GPT-5.5 (99, 90, 74), ahead of Cohere (95, 88, 56). Raw evidence on honeypots: 92% (88-96) against GPT-5.5's 97%.
- With the hardest decoys (nearest sibling topics), Jev matches GPT-5.5: CloudTrail name + summary 78% vs 74%, newsgroups 87% vs 88%.
- Cost: all 6,900 trials for about 50 cents, against about 50 dollars for GPT-5.5. Small loss in accuracy for a hundredfold saving makes this evaluation cheap enough to run on every fit.
- Same story from a third judge: summaries help the terse CloudTrail names; honeypot names are the weak spot, not the clusters.""",
        # 8. A harder test: nearby decoys (UN General Debate)
        """- PRELIMINARY. A second, harder version of the test, on a new collection: UN General Debate speeches, 1970 to 2015, about 55,000 passages, 274 topics on three layers.
- Flip the question round: the judge sees one passage it has never seen and picks which of 8 topics it came from. Chance is 12.5%.
- Random decoys: about 73-74% right. Decoys from the nearest topics on the map: 48% with the name, 54% with name and summary. Same names, about 20 points lower.
- The point: an easy test flatters topic names. Most of the job is telling a topic from its neighbours, so that's the test to report.
- Judge Claude Haiku; Claude Sonnet as judge gives the same pattern, a few points higher (77% vs 56% with name and summary).
- Sanity check: with the embeddings alone, nearest-centroid gets 98% and 87% on the same items. That's partly circular, since the topics were built from those same embeddings, so it isn't a contest between vectors and names. It does show the passages are identifiable: what's lost is in squeezing a topic into a few words.""",
        # 9. Broad topics need words, not examples
        """- PRELIMINARY. Same test, now comparing four ways to describe a topic: its keywords, its name, its name and summary, or three of the example passages the namer saw.
- Finest topics (about 275 passages each): all four are close, 42-50%, with name and summary on top.
- Broadest topics (5,000 to 8,000 passages each): keywords, names and summaries 62-74%; three raw examples 11%, below chance. Both judges agree on that collapse (Sonnet: 12%).
- Three examples from a huge pile look like a random mix. That is the case for naming and summarising: it's how a reader, or an agent, gets the gist of something too big to sample.
- Careful: whether the summary beats the name on broad topics depends on the judge (Haiku 74% vs 65%; Sonnet 68% vs 68%). Claim only the examples result.
- Things we tried that made no measurable difference: showing the namer 4 to 64 examples, and Haiku vs Sonnet as the namer. Run-to-run noise in naming is about 1-2 points.""",
        # 10. Divider
        """Section 6: Toponymy for Search.""",
    ],
    # ------------------------------------------------------------------ 8. Agent experiments
    "AgentExperiments": [
        # 0. How would we know it helps an agent?
        """- Three questions: does the tree help an agent find what matters, does it help it count and compare across a collection, and do the names themselves matter?
- All preliminary. These are first experiments, built in late 2026; say plainly what is early.""",
        # 1. Toolbox
        """- What the agent gets: a handful of tools over a Toponymy hierarchy. List topics at a level; get one topic's summary, keyphrases and subtopics; sample the documents behind it; search the topics; find where a document sits; and count a topic's documents by year or region.
- Built as plain function-calling tools for these experiments. Wrapping them as an MCP server is the obvious next step.
- The names and summaries are how the agent decides where to look; the evidence is how it checks.""",
        # 2. Experiment setup
        """- A collection with planted facts: 4,500 real 20 Newsgroups posts, each given a synthetic year and region, so every answer is known exactly and the model can't know it from training. Ground truth comes from the labels only, not from the tree and not from a keyword rule, so no setup is favoured by how answers are scored.
- 40 questions: 20 "find posts about X" (described in plain words, without the newsgroup's jargon), 16 "which of two subjects has more posts in this region or period", 4 "which region leads on this subject since 2012".
- Four setups: no tools (what the model knows), keyword search, semantic search, and semantic search plus the Toponymy tree tools. A 12-call budget; three runs per question (two for Sonnet).
- Three models: Claude Haiku, Claude Sonnet, GPT Luna.""",
        # 3. Results
        """- PRELIMINARY. The honest headline: adding the tree to semantic search makes no measurable difference on these questions. Tree minus semantic: Haiku -0.00, Sonnet -0.00, Luna -0.08; every interval includes zero.
- Both beat keyword search, and everything beats no tools (about 0.2), so the questions do need the collection.
- Why no win: most of these questions can be answered by finding a few good documents, and semantic search is already good at that. Search here could also filter by year and region, which makes counting easier than it would be in practice.
- An earlier, smaller run showed the tree ahead (+0.13 over semantic search); it didn't hold up in this larger run with more models. Good reason to be cautious about any single result.
- Cost: about $2 for all Haiku runs, $2.50 for Luna, $42 for Sonnet.""",
        # 4. Shuffled names
        """- PRELIMINARY. A control: keep the tree exactly as it is, same topics, same documents, same sizes, but shuffle the names, summaries and keywords among the topics of each layer.
- Finding posts: no change (0.87 vs 0.87). The agent leans on search for that.
- Counting and comparing: 0.80 with real names, 0.60 shuffled. When the agent uses the tree to count, it trusts the names, and wrong names send it wrong.
- So the names are doing real work when they're used. The open question is which tasks make an agent rely on them, and how to make that pay off.
- Claude Haiku only, the four setups that include the tree pooled.""",
        # 5. What these results are, and aren't
        """- Say it plainly: these are preliminary experiments, from late 2026. Real results will need stronger evaluation and better experiments.
- What we can say: names and summaries beat a few raw examples for broad topics; nearby decoys make the naming test honest; on lookups, plain retrieval is already enough; when an agent counts, the names matter.
- What it will take: human baselines and more judges; harder questions whose answers need the whole collection rather than a few documents; bigger collections, where search can't sample its way to the answer (the UN corpus, 55,000 passages, is next); ground truth that doesn't depend on any one model.
- This is where ideas from the room would help most. Lead into the discussion.""",
        # 6. Divider
        """Section 9: Future Directions.""",
    ],
    # ------------------------------------------------------------------ 9. Future
    "Future": [
        # 0. Next: five concrete projects
        """1. Finish the refactoring.
2. Build cyber annotation modules.
3. Build an evaluation framework: the naming test you saw is the first piece.
4. Use it to find which modules and pipelines help, for analysts and agents, on cyber and more traditional data.
5. Incremental topic name updates: inject prior names, keep topics consistent over time. Preliminary work exists on a temporal topic mapper.""",
        # 1. From signposts to infrastructure
        """- The arc of the talk: signposts on a map, annotations on a collection, infrastructure for discovery.
- Text, cyber, agents and temporal data mostly start as new annotators.
- Not all of it: updates and temporal data also need new machinery in the Executor, beyond annotators.""",
        # 2. Questions for the room
        """- Discussion: what would your agents need from a collection? Three questions: what should an agent know about a collection before it starts; where does topic structure already show up in your workflows; what would you trust an agent to name, and what would you check?
- Leave real time here. Side conversations about how people here use topic modelling are part of the point of being at this event.""",
        # 3. From Collections to Discovery
        """- Closing line: understanding a collection shows us what is worth asking.
- Same map as the opening question, now with Toponymy's top-level names: the collection tells us where to start.
- Thank the Toponymy contributors, including Kaleb Ruscitti.
- Questions.""",
    ],
}

# Notes for slides kept in code but out of this deck's flow (see Future.long_documents_aside).
ASIDES = {
    "long documents": """- There are big open questions around this work, and this is a huge one: long documents.
- Toponymy sees chunks. Tracking a document across its chunks matters, but it is not a Toponymy problem and not this project's to solve.
- Calling it out so it isn't the elephant in the room.""",
}

NOTES["IgniteOpening"] = [
    # 0. Title
    """- Introduce yourself and the Tutte Institute for Mathematics and Computing in your own words: who we are, what we work on, why unsupervised learning on big unlabelled collections is our bread and butter.
- Title: Beyond the Map. Subtitle says the pitch: turning collections into context, for analysts and for agents.""",
    # 1. Open-source tools from the Tutte Institute
    """- Why listen to us on this: the Tutte Institute builds widely used open-source tools for exactly this problem.
- UMAP makes maps of embeddings; HDBSCAN finds clusters in them. If you've used BERTopic, you've used both, and they sit underneath many tools for exploring and visualising embeddings, including RAG explorers. (Not RAG retrieval itself: that runs on the raw embeddings.)
- DataMapPlot draws interactive maps. Toponymy, the subject today, names the clusters with a language model.
- (Say your own part in these here, if you want to.)""",
    # 2. Ask your agent: what's in this collection?
    """- The hook. Give an agent RAG over 50,000 documents and ask it what's in there. It can't really answer: search finds a relevant passage, but it needs a question, and a new collection doesn't come with one.
- Analysts have the same problem. Before you can ask good questions you need to know what's there.""",
    # 3. A table of contents for collections
    """- What we built: Toponymy clusters a collection and has a language model name every cluster, at several levels. A table of contents you can read, browse or hand to a program.
- These are real top-level names on a real collection (20 Newsgroups), no query needed.
- Then the question this talk is really about: does it help an agent? We tested it. The answer isn't what we hoped, and I'll show you exactly what we found.""",
    # 4. Four questions
    """- The roadmap, so you can tell where we are. Four questions, and each section divider shows which one we're on.
- 1. What's in this collection: what Toponymy does, what it took to handle cyber data that isn't prose, briefly how it's built, and what more it can say beyond names (summaries, explanations).
- 2. Can we trust what it says: testing the names, with language models as judges.
- 3. Does it help an agent: searching a topic tree, then our first agent experiments.
- 4. Your turn: how would you use a structure like this in your agents, and how would you know it was helping? Are we asking the right questions?""",
    # 5. Divider
    """Question 1: What's in this collection? Section: Making Collections Legible.""",
]


# Notes for opt-in slides (ReviewSlide.EXTRA), shared by the talk variants.
EXTRA_NOTES = {
    "whole_cluster": """- The obvious alternative, and the question an agent builder will ask: why not hand the language model every document in the cluster and ask what the topic is?
- Cost first. On this 20 Newsgroups run that's about 10.9 million tokens (every document, re-read at every layer), against about 0.9 million for the evidence Toponymy sends: roughly 12 times less. Tokens if you pay per call, GPU time if you own the hardware.
- One topic, space exploration: about 205,000 tokens of posts against about 10,000. The biggest topic is about 550,000 tokens in a single prompt, past most context windows.
- Quality is the next question, and the next slide answers it for one corpus.
- Counts use the GPT-4 tokenizer as a yardstick; Toponymy's figure includes keyphrases and subtopic names and a rough allowance for instructions.""",
    "whole_cluster_test": """- PRELIMINARY, run December 2026. UN General Debate speeches: every topic named twice by the same model, once from Toponymy's evidence (16 example passages, keyphrases, subtopic names) and once from every passage in the cluster. Both namers, Claude Sonnet and Claude Haiku.
- Scored with the passage game I'll show in the evaluation section: held-out passages (neither namer saw them), eight candidate topics, decoys from the nearest topics, Claude Haiku judging. 259 topics on the two finest layers, where every topic got a whole-cluster name.
- Result: no better. Name and summary, nearest-topic decoys: Sonnet 52% Toponymy vs 49% whole cluster; Haiku 49% vs 50%. Two other games (pick the member passage; guess the peak decade) agree. Of 20 paired comparisons, two have intervals clear of zero and both favour Toponymy.
- Cost: about 28 times the input tokens (28.6M vs 1.0M to name every topic). About $50 on Sonnet and $9 on Haiku for the whole-cluster naming.
- And it can't do the broad topics at all: 12 of the 22 broadest topics needed more than a million tokens, the context limit, so they got no name. We also hit rate limits within minutes.
- Caveats: one corpus, one judge; the whole-cluster prompt is simpler than Toponymy's (no keyphrases or subtopic names), and these models know a lot about the UN already. This is exactly the kind of ablation the annotator framework is for.""",
    "annotator_search": """- Back to the annotators. Because each one is a small, isolated class with declared inputs and outputs, they're cheap to write, and an agent can write them: a different summary prompt, a cyber statistic, a name built from rare terms, an explanation that contrasts siblings.
- Drop each candidate in, run it on the same tree, and you have a search over the naming space, by people or by a swarm of agents. The names on the left are illustrative.
- The catch is the box on the right: you need a trustworthy way to tell which annotators actually made the names better. Without that, a swarm just generates plausible-looking variety.
- Which is the next question: can we trust what it says?""",
}
