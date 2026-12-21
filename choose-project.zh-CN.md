# 选择课程项目

[英文原文](choose-project.md) · [学习目录](学习路线.zh-CN.md)

## 把选题写成可以验证的问题

原文是团队将课程项目整理成论文的经验分享。自学时可以先完成一个小而完整的对照实验。

**示例问题**　在相同的螺旋数据与划分下，增加 ReLU 隐藏层能否提高验证集准确率？

1. 先跑通[两层网络案例](neural-networks-case-study.zh-CN.md)，再给它补上训练集与验证集划分。
2. 固定数据划分和预处理，比较线性模型与两层网络。记录学习率、训练轮数和随机种子。
3. 同时报告训练集和验证集结果。检查误分类点集中在边界、原点附近还是特定类别。
4. 总结哪些差异能由实验支持、哪些只是推测。公开分享前再核实数据和代码的许可。

原讲义中的组队、选题、搭建项目、展示、投稿和扩大影响分别对应不同阶段。完成第一次实验不需要以投稿为目标。

---

<details><summary>展开原讲义与辅助初译（含英文原文）</summary>

> 引用块为机器初译，未逐句校对。公式、术语和代码以英文原文为准。阅读时可先用上方的中文说明梳理概念。

*This tutorial was originally contributed by [Leila Abdelrahman](http://leilaabdel.com/), [Amil Khanzada](https://www.linkedin.com/in/amilkhanzada), [Cong Kevin Chen](https://www.linkedin.com/in/cong-kevin-chen-11544186/), and [Tom Jin](https://www.linkedin.com/in/tomjinvancouver/) with oversight and guidance from [Professor Fei-Fei Li](https://profiles.stanford.edu/fei-fei-li) and [Professor Ranjay Krishna](http://www.ranjaykrishna.com/).*



Taking a course project to publication is a challenging but rewarding endeavor. Starting in CS231n in Spring 2020, our team spent hundreds of hours over seven months to publish our project at the [ACM 2020 International Conference on Multimodal Interaction](http://icmi.acm.org/2020/)! We aim to share tips on creating a great project and how you can take it to the next level through publication.

<div class='fig figcenter fighighlight'>
<a href="https://github.com/fusical/emotiw">
<img alt="W3Schools" src="assets/student-post-files/fusical.gif"> </a>
</div>



Here is a link to [our paper 📄](https://dl.acm.org/doi/abs/10.1145/3382507.3417966) and [corresponding pdf](https://github.com/fusical/emotiw/blob/master/acm_fusical_paper.pdf) for the 2020 ACM ICMI!
<br>

> 目录 ______________________________

## Table of Contents 📖

- [CS231n: Taking a Course Project to Publication](#选择课程项目)
  - [Picking your Team 🤝](#picking-your-team-)
  - [Choosing your Project 🎛](#choosing-your-project-)
  - [Building the Project 👷🏽](#building-the-project-)
  - [Showcasing your Work 📽](#showcasing-your-work-)
  - [Refining for Publication 📄](#refining-for-publication-)
  - [Maximizing your Impact 🙌](#maximizing-your-impact-)
  - [Conclusion](#conclusion)

> 选择你的团队 \\\\\\ \ \

## Picking your Team 🤝

> 虽然单独工作似乎更快、更舒适，但一般不建议这样做。参加课程的主要优势之一是通过在项目上共事时数，与同学建立"密集网络". 另外，你们有才华的同学们 可能实际上就是伪装的老师! 如果做得正确，与团队合作就更有趣了，通过不同意见，可以产生更大的创造力和影响力。

Although working alone may seem faster and more comfortable, it is generally not recommended. One of the primary advantages of taking a course is building a "dense network" with classmates through spending hours together working on the project. Additionally, your talented classmates may actually be teachers in disguise! If done correctly, working with a team is a lot more fun and lends for greater creativity and impact through differing opinions.

> 投入好时机来选择队友是CRITICAL，因为他们会塑造你的思维，支配你的理智，加入你的终身网络，并最终决定你的项目的成功.尽早开始搜索(如课程开始前)，以便你有足够的时间考虑不同的想法并击出跑动。

Investing good time to choose your teammates is CRITICAL, as they will shape your thinking, dictate your sanity, join your lifelong network, and ultimately determine the success of your project. Start your search as early as possible (e.g., before the course starts) so that you have enough time to consider different ideas and hit the ground running.



Have a sense of what you want to do and who you want to work with. Post your interest on Piazza and evaluate others. Join a Slack channel for your area of interest (e.g., #bio_healthcare). Interview folks through project brainstorming video calls. Consider their experience in machine learning, motivation, and personality. Specifically, when evaluating your potential team members' deep learning background, consider factors such as prior work experience, projects/publications, and AI courses in topics related to your intended project. Ask questions such as what kind of networks they would use to tackle your intended project, how they would go about finding data sources, and what tooling they are comfortable with (e.g., Google Colab or AWS). A good list of deep learning interview questions can be found on [Workera.ai](https://workera.ai/resources/deep-learning-algorithms-interview/).

> 最后，要灵活，选择你的团队。永远记住计划会改变，有些学生最终会放弃课程.打开您的通讯， 注意您的组中意外的变化， 在课程的终止期限之前。

Finally, be flexible and pick your group. Always keep in mind that plans can change, and some students do end up dropping the course. Be open in your communication and watch out for unexpected changes in your group before the course drop deadline.

> 挑选导师 请注意导师和支持对确保你的成功是宝贵的。找TA，教授，和/或行业导师 最适合指导你，并经常与他们见面.课程工作人员和导师一般都有兴趣帮助你成功，甚至将来可能给你写一封推荐信!

### Picking your Mentors
Do note that mentorship and support are invaluable in ensuring your success. Find the TA, professor, and/or industry mentors best suited to guide you and meet with them often. Course staff and mentors are generally interested in helping YOU succeed and may even write you a recommendation letter in the future!

<div class='fig figcenter fighighlight'>
  <img src='assets/student-post-files/choose-project-team.png' width=500px>
</div>

> 我看过所有TA的简介，然后去上班时间。 我们很幸运地找到克里斯蒂娜·袁，她做了类似的研究工作，并很快成为了我们善良的导师.Ranjay Krishna教授也非常乐意指导我们把项目出版。

### What We Did
We looked at the profiles of all the TAs and went to office hours. We were lucky to find Christina Yuan, who had done similar research work and soon became a kind mentor for us. Professor Ranjay Krishna was also very kind to guide us in taking our project to publication.

> 选择您的项目 {}

## Choosing your Project 🎛

> 你所做的是非常重要的，因为它决定了你的享受，并为未来的研究建立了基础。

What you do is very important, as it determines your enjoyment and builds your foundation for future research.

> CS231n 项目样本类别

### Sample Categories of CS231n Projects



Past projects can be found here on the [the course website](http://cs231n.stanford.edu/2020/project.html) and include categories such as:

> 1. 国家相片分类 2.相片分解 3.视频处理 4. 三维深学习 5.感官分析 6.物体探测器 7.数据增量 8.与有线电视新闻网和光谱图像的音频分析

1. Image Classification
2. Image Segmentation
3. Video Processing
4. 3D Deep Learning
5. Sentiment Analysis
6. Object Detection
7. Data Augmentation
8. Audio Analysis with CNNs and Spectrogram Images



### Consider [SMART Goals](https://en.wikipedia.org/wiki/SMART_criteria)

> 具体

#### Specific

> 你到底想回答什么问题? 还是你想深入探讨什么概念?具体项目适合重点，但要确保具有一定的通俗性。

What question are you exactly trying to answer, or what concept do you want to address in-depth? Specific projects are suitable for focus, but make sure it has some generalizability.

> 好例子: 产生深层假象

*Good Example:*
Generate Deep Fakes

> 坏例:在肺CT扫描上生成"深假"来改进医学影像分化。

*Bad Example:*
Generating Deep Fakes on lung CT scans to improve medical image segmentation.


> 量度 确定有业绩衡量标准，质量评估，以及其他基准，可以用来衡量你的工作成功与否.例子包括测试数据集的准确性和相对于人的性能。

#### Measurable
  Make sure there are performance metrics, qualitative assessments, and other benchmarks you can use to measure your work's success. Examples include accuracy on a test dataset and performance relative to a human.

> 坏例:创建高真实度图像重建。

*Bad Example:*
Create high-fidelity image reconstructions.

> 好例子:与原始图像相比，创建出低平方差错的高真图像重建。

*Good Example:*
Create high-fidelity image reconstructions with low mean-squared error difference compared to original images.

> 是否拥有完成项目任务的资源、工具和背景经验?选择无法实现的宏伟项目只会带来失望，现实一点。问问自己是否有计算能力(GPU，磁盘空间)，数据(是否开放访问，私人，是否要自己管理)，带宽(是否在忙于学期/季度)。

#### Attainable
Do you have the resources, tools, and background experience to accomplish the project's tasks? Choosing grandiose projects beyond reach can only bring disappointment, be realistic. Ask yourself if you have the computing power (GPUs, disk space), the data (is it open-access, private, do you have to curate it yourself), and the bandwidth (are you juggling a busy semester/quarter).

> 如果您正在做CV相关研究，您可以将相关内容纳入您的项目，您的主管可能愿意将数据或计算资源借出给您。 如果没有，通常会有一份由教职员赞助的寻找学生的项目的简短清单。

If you are currently doing CV related research, you can incorporate that into your project, and your supervisor may be willing to lend you data or compute resources. If not, there is usually a short list of faculty-sponsored projects looking for students.

> 坏例子:从面部视频中检测出癌症.之所以无法做到这一点，是因为不可能有一个足够大的、可以开放存取的数据集。

*Bad Example:*
Detection of cancer from facial videos.<br> This is not attainable because there is unlikely to be a large enough dataset that is open-access.

> 好例:可以利用开源回放和API的项目，或采用经过预训或微调的"深层学习"模式来工作。

*Good Example:*
Projects that can leverage open-source repos and APIs or work with pre-trained or fine-tuned Deep Learning models.

> 相关的CS231n需要您用CNN处理某种形式的2D像素数据.与TA讨论你的想法是很好的 知道项目与班级有多相干。 请确保项目与您的价值观和兴趣一致 。想想长远，在项目结束后五年，问自己，它是否丰富了您的兴趣和职业方向。

#### Relevant
CS231n requires you to process some form of 2D pixelated data with a CNN. <br> <br> Discussing your idea with the TAs is good to know how relevant the project is to the class. Make sure the project also aligns with your values and interests. Think long term, and ask yourself five years after the project ends if it enriched your interests and career direction.

> Bad 例:有主成分分析的Chirp分类。

*Bad Example:*
Chirp classification with principal component analysis.

> 好例子:使用CNNs识别对象. 我们把现场分析 和图像描述 用于情感识别 视频中的特质检测任务 纳入我们的项目。

*Good Example:*
Object recognition using CNNs. We incorporated feature detection tasks like scene analysis and image captioning for emotion recognition in videos in our project.

> 及时CS231n只持续了8-10周. 确保您能按照班级时间表完成你的目标。绘制计划，看看需要完成什么 什么时候完成! 这也许是最重要的。允许自己2至3周寻找团队并拟定提案，3至4周收集/预处理数据，并训练你的第一个模型与既定基准(Milestone)相抗衡，其余的则运行额外的模型，调音高参数并格式化你的报告.将Overleaf中的所有内容都登录起来，并重新将你的里程碑用于你最后的提交，这样过去几天里，一切都不会赶上你。

#### Timely
CS231n only lasts for 8-10 weeks. Make sure you can deliver your objectives along the class's timeline. Roadmap your project to see what needs to get done--and when! This is perhaps the most critical. <br> <br> Allow yourself 2-3 weeks to find a team and formulate a proposal, 3-4 to collect/preprocess data and train your first model against an established baseline (milestone), and the rest to run additional models, tune hyperparameters, and format your report. <br> <br> It's helpful to log everything in Overleaf and repurpose your milestone for your final submission so that everything doesn't catch up to you in the last few days.

> Bad Electric:一个需要两年时间才能收集，清理，整理原始数据的项目。

*Bad Example:*
A project that requires two years to collect, clean, and organize raw data.

> Good Electric:一个可以与现有数据集合作或花几个星期收集原始数据的项目.为我们EmotiW项目提供了一个现有的数据集， 所以我们可以花更多的时间来研究算法。

*Good Example:*
A project where you can work with existing datasets or spend a few weeks collecting raw data. For our EmotiW project, an existing dataset was provided to us, so we were able to spend more time on algorithms.

> 李飞飞教授的忠告

### Advice from Professor Fei-Fei Li

> 1. 国家最大化学习: 找到一个能够实现最大学习的项目。 2.可行性:确保在本季度的短时间内可以执行，特别是确保数据、评价计量和计算资源足以满足你的需求。长远考虑:不管主题如何，执行一个好项目，都会有利于您的工作申请。公司寻找具有坚实的技术背景，有能力执行和团队工作的人. 我认为他们对于具体的项目议题不会非常狭隘。

1. **Maximize learning:** Find a project that can enable your maximal learning.
2. **Feasibility:** Make sure it is executable within the short amount of time in this quarter, especially making sure that data, evaluation metric, and compute resources are adequate for what you want to do.
3. **Think long term:** Executing a good project regardless of the topic would benefit your job application. Companies look for people with a solid technical background and the ability to execute and work as a team. I don't think they will be very narrow-minded on the specific project topics.

> 建设项目

## Building the Project 👷🏽

> 在项目工作时，考虑这些小费以最大限度地发挥影响的潜力。

When working on the project, consider these tips to maximize the potential for impact.

> 云中活计

### Work in the Cloud

> 在Google Drive， Dropbox，或GitHub等服务中存储文档，代码，数据集，以及模型文件。

Store documentation, code, datasets, and model files in services such as Google Drive, Dropbox, or GitHub.

> 课程为您的项目提供AWS和GCP的学分.考虑利用这些资源，特别是在重计算方面。

The course offers AWS and GCP credits for your projects. Consider taking advantage of these resources, especially when it comes to heavy computing.

> 如果你计划使用Colab，考虑将你的模型检查站直接保存到您的斯坦福Google Drive文件夹来避免丢失文件.柯拉布还非常能同时进行多个实验，从而将你的工作平行化.注意不要让你的工作课时间暂停， 否则你可能会失去你的进展!

If you plan to use Colab, consider saving your model checkpoints directly to your Stanford Google Drive folder to avoid losing files. Colab is also great to parallelize your work as you can run multiple experiments simultaneously. Be careful not to let your work session time out, or you could lose your progress!


> 合作脑暴你的项目 在现场编辑，如Google Sheets和Google Docs 这样其他人就可以在同一工作空间工作。副页对于将最后报告作为团队进行抛光是极好的。

### Work Collaboratively
Brainstorm your projects on live-editors like Google Sheets and Google Docs so others can work in the same workspace. Overleaf is excellent for polishing the final report as a team.

> 与队友定期每周或每半周开会. 这确立了一种谨慎态度，有助于使每个人走上正轨，即使没有取得进展。

Set up regular weekly or semi-weekly meetings with your teammates. This establishes a cadence and helps keep everyone on track, even if no progress has been made.

> 写出你的代码，好像你将会把它展示给 某个不知道你项目的人 这对使你的方法透明化和可复制性是巨大的。

### Document Everything
Write your code as if you will be showing it to someone who has no idea about your project. This is great for making your methods transparent and reproducible.

> 记录所有你运行的实验(例如超参数调音)，即使它们不起作用，因为你可以在报告中写出它们。

Record all experiments you run (e.g., hyperparameter tuning) even if they don't work out, as you can write about them in your report.


> Be Organization 创建干净的文件结构 。给出文件夹和脚本精确的名称 。 从长远来看，组织可以节省你们团队的工作时间，即使不是几天。

### Be Organized
Create clean file structures. Give folders and scripts precise names. Organization saves your team hours, if not days, in the long run.

> 写你的笔记本，所以它们是可执行的 从上到下。 这样，如果你遭受了灾难性的数据丢失或者发现代码错误，你就可以顺利地返回并复制你的全部设置。

Write your notebooks, so they are executable top-to-bottom. That way, if you suffer a catastrophic data loss or discover a mistake in your code, you can smoothly go back and replicate your entire setup.

> 显示您的作品 {}

## Showcasing your Work 📽

> 沟通使项目难忘.提出一个有趣的标题， 确保以多种方式介绍你的作品。写报告之外， 创建一副滑板， 记录一段视频， 并练习谈论你的工作与TAs，教授，口语和视觉表演中的说辞技巧确保观众记得你的作品!

Communication makes the project memorable. Come up with a fun title, and make sure to present your work in multiple ways. Beyond the written report, create a slide deck, record a video, and practice talking about your work with TAs, professors, and industry experts. Articulation skills in oral and visual presentations ensure that the audience remembers your work!

> 在完成工程之前， 请花时间清理您的 GitHub 仓库， 或是在您还没有完成时制作 。添加一个强 README.md 文件，其中清晰地描述您的项目，并添加一个"如何"的指南，并附有示例.这样做可以使您的项目无障碍，并鼓励其他人在您的工作基础上更上一层楼。

Before completing the project, take the time to clean up your GitHub repository, or make one if you have not done so already. Add a strong README.md file with a clear description of your project and a "how-to" guide complete with examples. Doing so makes your project accessible and encourages others to build upon your work.



If you are submitting to a journal or conference, consider submitting a copy of your work to a preprint service like [arXiv](https://arxiv.org/). arXiv does not require peer-review and is commonly used by researchers within the CS field to disseminate their work. Publishing a preprint is a quick way to add to your list of publications on Google Scholar. You may also want to take 5 minutes to register and [ORCID](https://orcid.org/).

> 我们的挑战 四个人同时工作 我们的Github仓库自然变得有点难航行 因为每个人都使用一个稍有不同的命名方案多个被克隆的笔记本也从其他实验中被留下. 就我们而言，我们的目标一直是根据我们的成果提交一份宏伟的挑战文件，因此，通过项目完成来组织公共资料库至关重要。

### Our Challenges
With four people working simultaneously, our Github repository had naturally become a little hard to navigate since everyone used a slightly different naming scheme. Multiple cloned notebooks were also leftover from other experiments. In our case, our goal had always been to submit a grand challenge paper based on our results, so organizing public-facing repository by project completion was critical.

> 2020年，许多会议完全是虚拟的，因此，制作一个精细的视频演示更为重要，因为这将最终成为会议议事录的一部分。

In 2020, many conferences were entirely virtual, which made it even more important to have a polished video presentation as this would end up as part of conference proceedings.

> 我们所做的一切，我们确保了我们的Github 存储库 反映我们的结果， 我们利用这个机会，将多个数字嵌入到 README 中， 使它具有视觉吸引力和容易理解。

### What We Did
We made sure our Github repository reflected our results, and we took the opportunity to embed multiple figures into the README to make it visually appealing and easily understandable.

> 我们选择了"Fusical"这个游戏的取名，并创造了一图一的视觉，总结了我们高层次的作品.这使得人们在会议期间很容易提及我们的工作，使我们能够谈论我们的项目，而不会把与会者与不同的幻灯片混淆起来。

We chose the playful title "Fusical" and created a one-figure visual that summarized our work at a high-level. This made it easy for people to reference our work during the conference, allowing us to talk about our project without confusing attendees with different slides.

> 精炼以待出版

## Refining for Publication 📄

> 在为出版而精炼时，请问自己:我给这些对话带来了什么新内容? 这可以来自新颖或超乎最先进的方法.在整个完善过程中加强这一问题对于成功出版至关重要。

When refining for publication, ask yourself: *What am I bringing to the conversations that is new?* This can come from novelty or exceeding state-of-the-art methods. Reinforcing this question throughout refinement is critical for successfully publishing.

> 下一步是找到合适的刊物或会议，以发表给大家.与大多数科学领域不同，由于出版周转时间和该领域内知名度较高，CS和AI倾向于重视会议提交材料而不是期刊提交材料. 会议很有趣，可以让你与其他想法相同的人建立网络。

The next step is to find the right journal or conference to publish to. Unlike most science fields, CS and AI tend to value conference submissions over journal submissions due to the publication turnaround time and higher visibility within the field. Conferences are fun and allow you to network with other like-minded individuals.



In Computer Vision, you'll find conferences of all sizes happening at different times throughout the year. Top conferences include [CVPR](http://cvpr2021.thecvf.com/), [ICCV](http://iccv2021.thecvf.com/home), and [ECCV](https://eccv2020.eu/), but due to their popularity, it might be challenging to get a successful submission. Because many students choose to do an application-based project, consider niche conferences depending on your project's topic. For instance, teams who developed a model to determine student engagement in the classroom might consider submitting to [AIED](https://aied2020.nees.com.br/). Talking to your mentors might also help narrow down the specific method or venue of publication. Keep in mind that Stanford does offer some [travel grants](https://undergrad.stanford.edu/opportunities/research/get-funded).


> 围绕工作进行反复讨论对于创造出高质量的出版物工作至关重要。完善写作，优化代码，制作质量数字是需要考虑的重要要点.参考专家的工作，并征求意见。医生胡安·卡洛斯·尼布尔斯的出版页面是一个好的例子。

Iterating over the work is essential for creating publication-quality work. Improving the writing, optimizing the code, and making quality figures are vital points to consider. Reference the work of experts and reach out for advice. [Dr. Juan Carlos Niebles' publications page](http://www.niebles.net/publications/ ) is a good example.

> 出版物是一个漫长的过程，部分是由于同行审议。检查您的呈文， 可能存在不明确的领域或声称， 没有证据 。保证你明白你的实验参数 并要求你团队以外的人审查论文

Publications are a lengthy process, partly due to peer review. Review your submission for possible ambiguous areas or claims that are unsubstantiated. Ensure you are clear with your experiment parameters and ask someone outside your team to review the paper.

> 为同行评审的期刊或会议记录撰写文章与编写项目报告有很大不同，但该项目有助于指导最终文件的内容。

Writing for a peer-reviewed journal or conference proceedings is very different than preparing a project report, yet the project helps guide what goes into the final paper.



### Our Challenges
While we made advances during the CS231n course, we didn't believe our models were novel enough for publication just yet. Based on guidance from our mentors, we looked for opportunities to differentiate our work from others. Because our project was part of the [EmotiW grand challenge](https://sites.google.com/view/emotiw2020), one of the motivating factors was to continue exploring additional methods to improve our validation performance before the submission deadline.

> 根据文献搜索，我们发现其他群体用于情绪分类(如音频，姿势)的方式中常见的模式. 因此，我们集中探索了我们感到有价值的两个新方式:图像标题(寻找某些物体或环境，如抗议，与特定情绪程度相关)和笑声探测(因为一个音频剪辑中经常出现笑声表示积极)感觉。 我们利用经过修改的显要地图和消化研究，试图证明所有这些方法对于更令人信服的论点的用处。

### What We Did
Based on a literature search, we found common patterns in the modalities used by other groups for sentiment classification (e.g. audio, pose). As a result, we focused on exploring two novel modalities that we felt had value: image captioning (to look for certain objects or settings, such as protests, that are correlated with a specific degree of sentiment) and laughter detection (since the presence of laughter in an audio clip quite often indicates a positive sentiment). Using modified saliency maps and ablation studies, we tried to demonstrate the usefulness of all of these modalities for a more convincing argument.

> 总体而言，我们达到大约64%的测试精度。由于没有公共领导板，我们与其他团体相比的情况最初还存在不确定性，但我们相信我们的做法，因为它大大地打破了基线。 虽然我们最终排名在前三名得分以下，但由于我们的新发现，我们仍然能够在会议上发表我们的工作，这说明测试数据的表现只是许多强调要公布的标准。

Overall, we attained a test accuracy of approximately 64%. Because there was no public leaderboard, there was initial uncertainty about how we fared compared to other groups, but we were confident in our approach as it beat the baseline by a large margin. Although we ultimately ranked below the top three winning scores, we were still able to publish our work at the conference due to our novel findings, demonstrating that the test data performance is only of many criteria stressed for publication.

> 我们的课程项目与出版物之间的差别

### Differences Between our Course Project and Publication Paper



#### Course Project
- More focus on error analysis and experiments that went wrong.
- Tendency towards experimental approaches, as the course timeframe was too short for pretraining and auxiliary data.
- Significant time spent on "invisible" setup work for the project's infrastructure (preprocessing, APIs, and overall backbone).
- Our original CS231n original project submission can be found [here](https://github.com/fusical/emotiw/blob/master/cs231n_project_report.pdf).

> 出版物文件——更注重我们做法的新颖性，强调打破竞争基线。

#### Publication Paper
- More focus on the novelty of our approach and emphasis on beating the competition baseline.
- The video presentation was longer and required more detail.
- Ran more experiments and hyperparameter tuning.
- Our official published paper can be found [here](https://dl.acm.org/doi/abs/10.1145/3382507.3417966) and [as a pdf](https://github.com/fusical/emotiw/blob/master/acm_fusical_paper.pdf).

> 如果你得不到你所希望的结果， 也不要害怕提交它， 坏的审查者可以做的是拒绝， 并且来自该领域的专家的反馈总是很有价值的!

*If you don't get the results you were hoping for, don't be scared to submit it anyway - the worst reviewers can do is say no, and feedback from experts in the field is always valuable!*



## Maximizing your Impact 🙌
Your project has worth and impact. Presenting at global conferences (we presented at the 2020 ICMI) is a great way to share your results and findings with other academic and industry experts, but there are other options. Do you think your idea can be deployed in practice? Stanford has resources and opportunities to help students continue to pursue their ideas, including the [Startup Garage](https://www.gsb.stanford.edu/experience/learning/entrepreneurship/courses/startup-garage), a hands-on project-based course to develop and test out new business concepts, and the [Vision Lab](http://vision.stanford.edu/people.html).

> 如果你的想法更注重研究 找一些可能在这个领域工作的教授 并给他们介绍你的想法 你可能有机会继续你的项目，作为一个独立的研究项目，或者将你的想法应用到更广泛的和重要的数据集或类似研究领域的中枢。

If your idea is more research-focused, seek out professors who might work in the domain area and pitch them your thoughts. You might have opportunities to continue your project as an independent study project or apply your idea to more extensive and significant datasets or pivot to similar research areas.

> 结论

## Conclusion

> 辛苦而快乐是因为我们有一支好队伍! 我们希望大家都欣赏关于从集思广益到影响深远的演讲和出版物的项目进程的这些提示。 这些小费可以伸缩 我们希望你们也用到其他的尝试中

It was hard work and fun because we had a good team! We hope you all enjoy these tips on the process of taking a project from brainstorming to impactful presentations and publications. These tips are scalable, and we hope you use them in other endeavors as well!

</details>
