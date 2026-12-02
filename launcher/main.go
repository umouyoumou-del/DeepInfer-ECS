// deepinfer-ecs.exe - the Windows launcher installed by the DeepInfer-ECS MSI.
//
// It exists because the Python side cannot be installed by the MSI itself: the
// dependencies (PyTorch, CuPy) are 2-3 GB and depend on the driver's CUDA
// version, and writing into Program Files during install would need admin
// rights for every later update.  So the MSI ships the source as app.zip and
// this launcher provisions a private environment on first use:
//
//	%LOCALAPPDATA%\DeepInfer-ECS\src      the extracted source tree
//	%LOCALAPPDATA%\DeepInfer-ECS\venv     the private virtual environment
//	%LOCALAPPDATA%\DeepInfer-ECS\installed.txt   what was installed when
//
// Commands: server (default), cli, bench, info, setup, clean, --version.
package main

import (
	"archive/zip"
	"bufio"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"
)

const appVersion = "1.3.0"

const banner = `
  DeepInfer-ECS %s - Expert Coordination System
  MoE inference on memory-constrained GPUs, with contexts of millions of tokens.

  个人、教学、学术研究与非商业用途免费；商业用途需取得书面授权。
  Free for non-commercial use. Commercial use requires a license: COMMERCIAL-LICENSE.md
`

func main() {
	fmt.Printf(banner, appVersion)

	args := os.Args[1:]
	command := "server"
	if len(args) > 0 {
		// 只有既不是命令名也不是启动器自身开关的参数才留给下游命令（如 "-hf coder"）。
		first := args[0]
		if !strings.HasPrefix(first, "-") {
			command = first
			args = args[1:]
		} else if isLauncherFlag(first) {
			command = first
		}
	}

	switch command {
	case "server", "cli", "bench", "info", "setup", "clean":
	case "version", "--version", "-v":
		fmt.Printf("deepinfer-ecs %s (%s/%s, go %s)\n", appVersion, runtime.GOOS, runtime.GOARCH, runtime.Version())
		return
	case "help", "--help", "-h":
		usage()
		return
	default:
		fmt.Fprintf(os.Stderr, "unknown command %q\n\n", command)
		usage()
		os.Exit(2)
	}

	root, err := exeDir()
	if err != nil {
		fail("cannot locate the installation directory: %v", err)
	}
	state, err := stateDir()
	if err != nil {
		fail("cannot locate %%LOCALAPPDATA%%: %v", err)
	}

	if command == "clean" {
		clean(state)
		return
	}

	if !ready(state) {
		if command == "info" && !fileExists(filepath.Join(state, "venv", "Scripts", "python.exe")) {
			// nothing installed yet: still useful to report the machine
			reportOnly(root, state)
			return
		}
		fmt.Println("首次运行，需要先创建独立环境。")
		if err := setup(root, state); err != nil {
			fail("%v", err)
		}
	}
	if command == "setup" {
		fmt.Println("\n环境已就绪。")
		return
	}

	if err := launch(state, command, args); err != nil {
		fail("%v", err)
	}
}

// isLauncherFlag 判断首参数是否是启动器自身的开关（而不是要透传给下游命令的选项）。
func isLauncherFlag(arg string) bool {
	switch arg {
	case "--version", "-v", "version", "--help", "-h", "help":
		return true
	}
	return false
}

func usage() {
	fmt.Print(`用法 / usage:
  deepinfer-ecs [server] [选项]   起网页与 API（默认命令）
  deepinfer-ecs cli     [选项]   终端对话
  deepinfer-ecs bench   [选项]   测速
  deepinfer-ecs info             打印 GPU / CUDA / PyTorch / CuPy 状态
  deepinfer-ecs setup            重建独立环境（升级依赖时用）
  deepinfer-ecs clean            删除 %LOCALAPPDATA%\DeepInfer-ECS（含 venv，约数 GB）
  deepinfer-ecs --version

模型参数与 deepinfer-server / deepinfer-cli 完全一致，例如：
  deepinfer-ecs server -hf coder
  deepinfer-ecs cli -m DeepSeek-V2-Lite-Chat-Q4_K_M.gguf -p "法国的首都是哪里？"

环境变量：
  DEEPINFER_HOME         改状态目录（默认 %LOCALAPPDATA%\DeepInfer-ECS）
  PYTHON                 指定用来建 venv 的解释器
  DEEPINFER_TORCH_INDEX  追加 pip 索引（如 https://download.pytorch.org/whl/cu121）
  DEEPINFER_YES=1        安装时不再询问
  DEEPINFER_NO_BROWSER=1 起服务后不自动打开浏览器
`)
}

// ---------------------------------------------------------------- paths ----

func exeDir() (string, error) {
	exe, err := os.Executable()
	if err != nil {
		return "", err
	}
	exe, err = filepath.EvalSymlinks(exe)
	if err != nil {
		return "", err
	}
	return filepath.Dir(exe), nil
}

func stateDir() (string, error) {
	if custom := os.Getenv("DEEPINFER_HOME"); custom != "" {
		return filepath.Abs(custom)
	}
	base := os.Getenv("LOCALAPPDATA")
	if base == "" {
		return "", errors.New("LOCALAPPDATA is not set")
	}
	return filepath.Join(base, "DeepInfer-ECS"), nil
}

func venvPython(state string) string {
	return filepath.Join(state, "venv", "Scripts", "python.exe")
}

func venvEntry(state string, name string) string {
	return filepath.Join(state, "venv", "Scripts", name+".exe")
}

func ready(state string) bool {
	return fileExists(venvPython(state)) && fileExists(filepath.Join(state, "installed.txt"))
}

func fileExists(path string) bool {
	st, err := os.Stat(path)
	return err == nil && !st.IsDir()
}

// ---------------------------------------------------------------- setup ----

func setup(root, state string) error {
	appZip := filepath.Join(root, "app.zip")
	if !fileExists(appZip) {
		return fmt.Errorf("找不到 %s——安装不完整，请重新运行 MSI", appZip)
	}

	pyPrefix, pyVersion, err := findSystemPython()
	if err != nil {
		return fmt.Errorf("找不到 Python 3.10+（64 位）。请先安装 https://www.python.org/downloads/ 后重试：%v", err)
	}
	fmt.Printf("使用 Python %s（%s）\n", pyVersion, strings.Join(pyPrefix, " "))
	fmt.Printf("环境目录：%s\n", state)

	if os.Getenv("DEEPINFER_YES") != "1" && !confirm("将下载并安装依赖（PyTorch 等，约 2-3 GB），现在开始？[Y/n] ") {
		return errors.New("已取消")
	}

	src := filepath.Join(state, "src")
	fmt.Println("\n[1/4] 释放源码 ...")
	if err := os.RemoveAll(src); err != nil {
		return err
	}
	if err := extractZip(appZip, src); err != nil {
		return fmt.Errorf("解压失败：%w", err)
	}

	venv := filepath.Join(state, "venv")
	if !fileExists(venvPython(state)) {
		fmt.Println("[2/4] 创建虚拟环境 ...")
		if err := runIn(state, append(pyPrefix, "-m", "venv", venv)...); err != nil {
			return fmt.Errorf("创建虚拟环境失败：%w", err)
		}
	} else {
		fmt.Println("[2/4] 复用已有虚拟环境")
	}

	pip := []string{venvPython(state), "-m", "pip", "install", "--disable-pip-version-check"}
	fmt.Println("[3/4] 更新 pip / wheel / setuptools ...")
	if err := runIn(state, append(pip, "--upgrade", "pip", "wheel", "setuptools>=77")...); err != nil {
		return fmt.Errorf("更新 pip 失败：%w", err)
	}

	fmt.Println("[4/4] 安装 DeepInfer-ECS 与依赖（这一步最久，可以离开一会儿）...")
	install := append([]string{}, pip...)
	// 构建依赖已在 [3/4] 装好，不必再为源码包单独开一次隔离环境（少下一份 setuptools）。
	install = append(install, "--no-build-isolation")
	if index := os.Getenv("DEEPINFER_TORCH_INDEX"); index != "" {
		install = append(install, "--extra-index-url", index)
	}
	install = append(install, src+"[cuda]")
	if err := runIn(state, install...); err != nil {
		return fmt.Errorf("安装依赖失败：%w", err)
	}

	stamp := fmt.Sprintf("version: %s\npython: %s\ninstalled: %s\n",
		appVersion, pyVersion, time.Now().Format(time.RFC3339))
	if err := os.WriteFile(filepath.Join(state, "installed.txt"), []byte(stamp), 0o644); err != nil {
		return err
	}
	return nil
}

func findSystemPython() ([]string, string, error) {
	if custom := os.Getenv("PYTHON"); custom != "" {
		if v, err := probePython([]string{custom}); err == nil {
			return []string{custom}, v, nil
		}
		return nil, "", fmt.Errorf("PYTHON=%s 不可用", custom)
	}
	candidates := [][]string{
		{"py", "-3.13"}, {"py", "-3.12"}, {"py", "-3.11"}, {"py", "-3.10"}, {"py", "-3"},
		{"python"}, {"python3"},
	}
	var lastErr error
	for _, c := range candidates {
		v, err := probePython(c)
		if err != nil {
			lastErr = err
			continue
		}
		return c, v, nil
	}
	return nil, "", lastErr
}

// probePython returns "3.12 (64-bit)" for a usable interpreter.
func probePython(prefix []string) (string, error) {
	probe := "import sys,struct;print('%d.%d.%d/%d'%(sys.version_info[0],sys.version_info[1],sys.version_info[2],struct.calcsize('P')*8))"
	out, err := exec.Command(prefix[0], append(append([]string{}, prefix[1:]...), "-c", probe)...).Output()
	if err != nil {
		return "", err
	}
	text := strings.TrimSpace(string(out))
	parts := strings.SplitN(text, "/", 2)
	if len(parts) != 2 {
		return "", fmt.Errorf("unexpected version output %q", text)
	}
	bits, err := strconv.Atoi(parts[1])
	if err != nil {
		return "", err
	}
	if bits != 64 {
		return "", fmt.Errorf("Python %s is %d-bit, need 64-bit", parts[0], bits)
	}
	major, minor := 0, 0
	if _, err := fmt.Sscanf(parts[0], "%d.%d", &major, &minor); err != nil {
		return "", err
	}
	if major != 3 || minor < 10 {
		return "", fmt.Errorf("Python %s is too old, need 3.10+", parts[0])
	}
	return fmt.Sprintf("%s (64-bit)", parts[0]), nil
}

func runIn(dir string, argv ...string) error {
	cmd := exec.Command(argv[0], argv[1:]...)
	cmd.Dir = dir
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
	return cmd.Run()
}

// ------------------------------------------------------------- extract -----

func extractZip(src, dst string) error {
	reader, err := zip.OpenReader(src)
	if err != nil {
		return err
	}
	defer reader.Close()
	for _, f := range reader.File {
		name := filepath.Clean(filepath.FromSlash(f.Name))
		if name == "." || strings.HasPrefix(name, "..") || filepath.IsAbs(name) {
			continue // zip slip
		}
		target := filepath.Join(dst, name)
		if f.FileInfo().IsDir() {
			if err := os.MkdirAll(target, 0o755); err != nil {
				return err
			}
			continue
		}
		if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
			return err
		}
		rc, err := f.Open()
		if err != nil {
			return err
		}
		out, err := os.OpenFile(target, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, f.Mode().Perm()|0o200)
		if err != nil {
			rc.Close()
			return err
		}
		_, copyErr := io.Copy(out, rc)
		rc.Close()
		out.Close()
		if copyErr != nil {
			return copyErr
		}
	}
	return nil
}

// -------------------------------------------------------------- launch -----

func launch(state, command string, args []string) error {
	exe := venvEntry(state, "deepinfer")
	if !fileExists(exe) {
		exe = venvPython(state)
		args = append([]string{"-m", "deepinfer.cli.main"}, args...)
	}
	full := append([]string{command}, args...)
	cmd := exec.Command(exe, full...)
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr

	if command == "server" && os.Getenv("DEEPINFER_NO_BROWSER") != "1" {
		url := fmt.Sprintf("http://127.0.0.1:%d/", portFrom(args))
		go func() {
			if waitForServer(url, 60*time.Second) {
				openBrowser(url)
			}
		}()
	}
	return cmd.Run()
}

func portFrom(args []string) int {
	for i, a := range args {
		if a == "--port" && i+1 < len(args) {
			if p, err := strconv.Atoi(args[i+1]); err == nil {
				return p
			}
		}
		if strings.HasPrefix(a, "--port=") {
			if p, err := strconv.Atoi(a[len("--port="):]); err == nil {
				return p
			}
		}
	}
	return 8080
}

func waitForServer(url string, budget time.Duration) bool {
	deadline := time.Now().Add(budget)
	client := &http.Client{Timeout: time.Second}
	for time.Now().Before(deadline) {
		if resp, err := client.Get(url); err == nil {
			resp.Body.Close()
			return true
		}
		time.Sleep(500 * time.Millisecond)
	}
	return false
}

func openBrowser(url string) {
	_ = exec.Command("rundll32", "url.dll,FileProtocolHandler", url).Start()
}

// --------------------------------------------------------------- misc ------

func reportOnly(root, state string) {
	fmt.Printf("安装目录：%s\n", root)
	fmt.Printf("状态目录：%s（尚未创建环境）\n", state)
	if v, err := probePython([]string{"python"}); err == nil {
		fmt.Printf("系统 Python：%s\n", v)
	} else {
		fmt.Println("系统 Python：未找到 3.10+ 64 位解释器")
	}
	fmt.Println("\n先运行一次 deepinfer-ecs setup 或直接起服务，会自动创建环境。")
}

func clean(state string) {
	fmt.Printf("将删除 %s（包含虚拟环境与缓存的源码，约数 GB）。\n", state)
	if !confirm("确定？[y/N] ") {
		fmt.Println("已取消。")
		return
	}
	if err := os.RemoveAll(state); err != nil {
		fail("删除失败：%v", err)
	}
	fmt.Println("已删除。重新启动会再次创建环境。")
}

func confirm(prompt string) bool {
	fmt.Print(prompt)
	line, err := bufio.NewReader(os.Stdin).ReadString('\n')
	if err != nil {
		return false
	}
	line = strings.ToLower(strings.TrimSpace(line))
	return line == "" || line == "y" || line == "yes"
}

func fail(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "\n错误： "+format+"\n", args...)
	fmt.Fprintln(os.Stderr, "\n按回车键退出 ...")
	bufio.NewReader(os.Stdin).ReadString('\n')
	os.Exit(1)
}
