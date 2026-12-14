# A follow-up model can miss people who need help

Discussion draft for clinical research teams. No outreach has been made.

When resources allow extra follow-up with one in three people, should a model predict who will miss a study goal? We simulated this decision using [three public studies](README.md), with separate training and evaluation groups. ParticleGAN 0.18.0 tied or trailed a simple logistic model in the number of shortfalls reached.

![Simulated review lists and missed outcomes](review.png)

The more important issue was **which outcome to predict**.

* Among people receiving a rivastigmine patch, the ParticleGAN list included just 11 of the 35 whose cognition and daily function both worsened. On average, the people left off the list needed more help with daily tasks by the follow-up score.
* In the COPD exercise comparison, a budget of ten reviews per program reached 17 people who missed a walking or symptom goal. Those selected had fewer symptoms at follow-up on average. Four could never have met the symptom goal because their initial score was already so low.
* In the bisphosphonate study, six variants with logistic regression identified 47 of 79 large lumbar bone-density losses in 68 slots. The study excluded people with smaller changes. It cannot tell us how many reviews would help in ordinary practice.

I would ask teams to specify the clinical action first, keep a separate assessment of current function and adverse effects, and compare any added support with usual care. A study of prediction alone cannot establish that a call helps. The exercises here used the same participants as earlier reports. There is no new treatment or patient selection recommendation.
