# AWS 云端环境

[英文原文](../../06-英文原版/aws-tutorial.md) · [学习目录](../../00-学习入口/01-学习路线.md)

## 历史资料 · 本地学习可以跳过

原文记录了课程团队如何把软件环境制作成亚马逊机器映像（AMI），再用该映像启动 EC2 实例。AMI 是模板，实例是启动后的计算资源。它们和本机安装的 Python 包属于不同层次。

原文的镜像标识、实例规格、控制台按钮和价格均来自早期课程环境。请勿照抄旧命令或将旧报价用于预算。前面的 [NumPy 实验](../../02-上机练习/02-从NumPy到注意力的六个实验.ipynb) 可以在普通 CPU 上完成。

---

<details><summary>展开原讲义与辅助初译（含英文原文）</summary>

> 引用块为机器初译，未逐句校对。公式、术语和代码以英文原文为准。阅读时可先用上方的中文说明梳理概念。

For GPU instances, we also have an Amazon Machine Image (AMI) that you can use
to launch GPU instances on Amazon EC2. This tutorial goes through how to set up
your own EC2 instance with the provided AMI. **We do not currently 
distribute AWS credits to CS231N students but you are welcome to use this 
snapshot on your own budget.**

> TL; DR for the AWS- savvy: 我们的图像是cs231n_caffe_torch7_keras_lasagne_v2， AMI ID: ami-125b2c72，位于我们-西一区.使用 g2.2x 大实例 。咖啡，火炬7，特亚诺，克拉斯和拉萨涅被预先安装.咖啡因的活塞装订器可供使用. 它有CUDA 7.5和CuDNN v3。

**TL;DR** for the AWS-savvy: Our image is
`cs231n_caffe_torch7_keras_lasagne_v2`, AMI ID: `ami-125b2c72` in the us-west-1
region. Use a `g2.2xlarge` instance.  Caffe, Torch7, Theano, Keras and Lasagne
are pre-installed. Python bindings of caffe are available. It has CUDA 7.5 and
CuDNN v3.



First, if you don't have an AWS account already, create one by going to the [AWS
homepage](http://aws.amazon.com/), and clicking on the yellow "Sign In to the
Console" button. It will direct you to a signup page which looks like the
following.

<div class='fig figcenter fighighlight'>
  <img src='../../assets/aws-signup.png'>
</div>

> 选择"我是一个新用户"的复选框，点击"在使用我们的安全服务器时签名"按钮，并跟随后页提供所需的细节. 他们要求信用卡信息 以及电话核查 电话和信用卡也准备好

Select the "I am a new user" checkbox, click the "Sign in using our secure
server" button, and follow the subsequent pages to provide the required details.
They will ask for a credit card information, and also a phone verification, so
have your phone and credit card ready.



Once you have signed up, go back to the [AWS homepage](http://aws.amazon.com),
click on "Sign In to the Console", and this time sign in using your username and
password.

<div class='fig figcenter fighighlight'>
  <img src='../../assets/aws-signin.png'>
</div>

> 签了字后，就会有这样一页的问候:

Once you have signed in, you will be greeted by a page like this:

<div class='fig figcenter fighighlight'>
  <img src='../../assets/aws-homepage.png'>
</div>

> 确保右上方的区域信息设置为 N.加利福尼亚州. 如果不是，则改为N.加州从下放菜单中选取

Make sure that the region information on the top right is set to N. California.
If it is not, change it to N. California by selecting from the dropdown menu
there.

> (注意后续步骤需要您账户由亚马逊"验证". 这可能需要2小时，在完成账户核查之前，您可能无法启动实例。 )

(Note that the subsequent steps requires your account to be "Verified" by
 Amazon. This may take up to 2 hrs, and you may not be able to launch instances
 until your account verification is complete.)

> 接下来，点击EC2链接(计算类下的第一个链接). 你会去一个这样的仪表板页:

Next, click on the EC2 link (first link under the Compute category). You will go
to a dashboard page like this:

<div class='fig figcenter fighighlight'>
  <img src='../../assets/ec2-dashboard.png'>
</div>

> 点击蓝色的“ Launch Enterpractice” 按钮， 您将重定向到如下页面 :

Click the blue "Launch Instance" button, and you will be redirected to a page
like the following:

<div class='fig figcenter fighighlight'>
  <img src='../../assets/ami-selection.png'>
</div>

> 点击左侧栏"Community AMIs"链接，搜索框中"cs231n". 你应该能看到AMI cs231n_caffe_torch7_keras_lasagne_v2(AMI ID:ami-125b2c72).选择 AMI， 并继续到下一步选择实例类型 。

Click on the "Community AMIs" link on the left sidebar, and search for "cs231n"
in the search box. You should be able to see the AMI
`cs231n_caffe_torch7_keras_lasagne_v2` (AMI ID: `ami-125b2c72`). Select that
AMI, and continue to the next step to choose your instance type.

<div class='fig figcenter fighighlight'>
  <img src='../../assets/community-AMIs.png'>
</div>

> 选择 g2.2x 大小实例类型，并点击"Review and Launch" 。

Choose the instance type `g2.2xlarge`, and click on "Review and Launch".

<div class='fig figcenter fighighlight'>
  <img src='../../assets/instance-selection.png'>
</div>

> 在下页，点击"启动"(LOUG)。

In the next page, click on Launch.

<div class='fig figcenter fighighlight'>
  <img src='../../assets/launch-screen.png'>
</div>

> 然后将提示您创建或使用已有的密钥页 。 如果您已经使用 AWS 并拥有密钥端口， 您可以使用它， 或者轮流通过从下放菜单中选择“ 创建新密钥对 ” 并给它取出您所选择的名称来创建新密钥 。 然后下载钥匙， 并把它保存在某个地方， 你不会意外删除。记住，如果你丢了钥匙， 就没有办法让你的身影。

You will be then prompted to create or use an existing key-pair. If you already
use AWS and have a key-pair, you can use that, or alternately you can create a
new one by choosing "Create a new key pair" from the drop-down menu and giving
it some name of your choice. You should then download the key pair, and keep it
somewhere that you won't accidentally delete. Remember that there is **NO WAY**
to get to your instance if you lose your key. 

<div class='fig figcenter fighighlight'>
  <img src='../../assets/key-pair.png'>
</div>

<div class='fig figcenter fighighlight'>
  <img src='../../assets/key-pair-create.png'>
</div>

> 一旦下载了您的密钥， 您应该将密钥的权限更改为仅使用 RW， In Linux/ OSX 您可以通过:

Once you download your key, you should change the permissions of the key to
user-only RW, In Linux/OSX you can do it by:

```
$ chmod 600 PEM_FILENAME
```> 这里的 PEM_FILENME 是您刚刚下载的. pem 文件的完整文件名 。


Here `PEM_FILENAME` is the full file name of the .pem file you just downloaded.

> 完成此任务后， 请点击“  Launch Events ”， 您应该看到显示您正在启动的屏幕 :

After this is done, click on "Launch Instances", and you should see a screen
showing that your instances are launching:

<div class='fig figcenter fighighlight'>
  <img src='../../assets/launching-screen.png'>
</div>

> 点击“ 视频实例” 查看您的实例状态 。 它应该在一段时间内改为"跑"和"通过2/2状态检查"，如下文所显示. 你现在可以进入这个案子了

Click on "View Instances" to see your instance state. It should change to
"Running" and "2/2 status checks passed" as shown below within some time. You
are now ready to ssh into the instance.

<div class='fig figcenter fighighlight'>
  <img src='../../assets/instances-page.png'>
</div>

> 首先，从案件清单中记录案件公开IP。 那么，做: 做一个

First, note down the Public IP of the instance from the instance listing. Then,
do:

```
ssh -i PEM_FILENAME ubuntu@PUBLIC_IP
```

> 现在你应该登录到这个例子。 你可以检查一下Cafe的工作原理:

Now you should be logged in to the instance. You can check that Caffe is working
by doing:

```
$ cd caffe
$ ./build/tools/caffe time --gpu 0 --model examples/mnist/lenet.prototxt
```

> 咖啡，西诺，火炬，克拉斯和拉萨格尼 已经安装完毕咖啡椒捆绑也默认可以提供.已经安装了CUDA 7.5和CuDNN v3。

We have Caffe, Theano, Torch7, Keras and Lasagne pre-installed. Caffe python
bindings are also available by default. We have CUDA 7.5 and CuDNN v3 installed.

> 如果遇到诸如下列错误:

If you encounter any error such as 

```
Check failed: error == cudaSuccess (77 vs.  0)  an illegal memory access was encountered
```

> 你也许想终止你的案子 重新开始 我很少看到这种情况，而且我不知道是什么原因造成的。

you might want to terminate your instance and start over again. I have observed
this rarely, and I am not sure what causes this.

> 关于如何使用这些实例:

About how to use these instances:

> 根目录只有 12GB， 而其中只有 ~ 3GB 是免费的 。 您应该有一个 60GB / mnt 目录， 用于放置您的数据、 模式检查点、 模型等 。 请记住， / mnt目录不会在重写/ 终止中持久存在 。指控。GPU 实例成本很高。明智地使用你的资金。 当您确定您已完成实例时终止它们( 磁盘存储也花费一定费用， 如果您有大磁盘脚印的话， 可能意义很大 ) 。 - 考虑创建自定义提醒， 以便在您没有做任何事情时自动停止您的事件 。 - 如果您需要访问一个大数据集， 并且不想使用 每次你旋转一个实例，最好的办法是为此创建一个AMI，并在配置您的实例时(在启动之前，但在你选择了AMI之后)将AMI附加到您的机器上。

- The root directory is only 12GB, and only ~ 3GB of that is free.
- There should be a 60GB `/mnt` directory that you can use to put your data,
model checkpoints, models etc.
- Remember that the `/mnt` directory won't be persistent across
reboots/terminations.
- Stop your instances when are done for the day to avoid incurring charges. GPU
instances are costly. Use your funds wisely. Terminate them when you are sure
you are done with your instance (disk storage also costs something, and can be
significant if you have a large disk footprint).
- Look into creating custom alarms to automatically stop your instances when
they are not doing anything.
- If you need access to a large dataset and don't want to download it every time
you spin up an instance, the best way to go would be to create an AMI for that
and attach that AMI to your machine when configuring your instance (before
launching but after you have selected the AMI).

</details>
