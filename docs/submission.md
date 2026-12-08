# 在 Windows 上提交 GitHub 私有仓库

## 一、检查报告

打开 [16 页报告 PDF](../report/main.pdf)，检查封面日期。重新编译的方法见 [README](../README.md#编译-latex)。

此作业的题面要求 3–4 人一组，个人提交通道或例外以老师、助教的答复为准。README 已说明本项目使用 AI 的环节。

## 二、在 GitHub Desktop 发布私库

1. 登录 GitHub Desktop。在已准备好的本地项目中，选择 **File → Add local repository…**，选中直接含有 `README.md`、`study` 和 `report` 的文件夹，然后点 **Add repository**。
2. 如果你手里只有 ZIP，先完整解压。ZIP 中没有 Git 的本地历史。在出现上述文件的文件夹打开终端，运行 `git init -b main`，再按第 1 步添加。这个命令需要 Git for Windows。
3. 已准备好的本地项目已有一次提交，可以直接发布。如果是从 ZIP 初始化的仓库，在左侧 **Changes** 查看变更。根目录应有 `README.md`、`.gitattributes`、`.gitignore`，报告在 `report/main.pdf`。保留默认勾选的项目文件，在左下 **Summary** 填写 `提交计算神经科学课程项目`，点 **Commit to main**。
4. 点上方 **Publish repository**。账号选择自己的 GitHub 个人账号，仓库名可用 `DelayedCueRNN`。**保持勾选 Keep this code private**，再点 **Publish repository**。[GitHub Desktop 发布本地项目](https://docs.github.com/en/desktop/adding-and-cloning-repositories/adding-an-existing-project-to-github-using-github-desktop?platform=windows)
5. 点 **Repository → View on GitHub**。确认仓库名旁显示 **Private**，主页直接显示中文 README，点击首页的报告链接能打开 16 页 PDF。复制仓库主页地址，形如 `https://github.com/你的用户名/DelayedCueRNN`，在课程平台提交。

## 三、提交后邀请助教

进入仓库网页的 **Settings → Collaborators → Add people**，选择课程公布的助教 GitHub 用户名并发送邀请。回到 **Collaborators**，邀请待接受时显示 **Pending**，接受后可在访问列表中看到助教账号。[GitHub 邀请个人私库协作者](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/repository-access-and-collaboration/inviting-collaborators-to-a-personal-repository)

## 使用命令行上传

也可在 GitHub 网页新建 **Private** 空仓库，创建时跳过 README、许可证和 gitignore 的初始化。在项目根目录运行下列命令，将 `OWNER/REPO` 换成实际用户名和仓库名。已有本地提交时从 `git remote add` 开始。

```powershell
git init -b main
git add --all
git status --short
git commit -m "Submit computational neuroscience project"
git remote add origin https://github.com/OWNER/REPO.git
git push -u origin main
```

推送后按上面的步骤核对仓库可见性、提交主页链接并邀请助教。[GitHub 命令行上传说明](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line/adding-locally-hosted-code-to-github)
