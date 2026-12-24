using System;
using System.IO;
using System.Text;
using System.Drawing;
using System.Diagnostics;
using System.Windows.Forms;
using System.Security.Cryptography;
using System.Threading.Tasks;

sealed class UpdateCenter : Form {
    static readonly string Here = AppDomain.CurrentDomain.BaseDirectory;
    static readonly string Root = Path.GetFullPath(Path.Combine(Here, @"..\.."));
    static readonly Color Gold = Color.FromArgb(237,193,124);
    static readonly Color Ivory = Color.FromArgb(245,235,218);
    readonly Label info, state;
    readonly Button update, rollback, launch;
    readonly ProgressBar progress;
    bool busy;

    Label Caption(string s, int x, int y, int w, int h, float size, Color color, bool bold=false) {
        var item = new Label {Text=s, Bounds=new Rectangle(x,y,w,h), ForeColor=color,
            Font=new Font("Malgun Gothic",size,bold ? FontStyle.Bold : FontStyle.Regular,GraphicsUnit.Pixel),
            UseMnemonic=false, TextAlign=ContentAlignment.MiddleLeft};
        Controls.Add(item);
        return item;
    }
    Button ActionButton(string title, int x, int w, string action, bool primary=false) {
        var b = new Button {Text=title,Bounds=new Rectangle(x,241,w,52),
            BackColor=primary ? Gold : Color.FromArgb(44,36,30), ForeColor=primary ? Color.Black : Ivory,
            FlatStyle=FlatStyle.Flat, Cursor=Cursors.Hand,
            Font=new Font("Malgun Gothic",17,FontStyle.Bold,GraphicsUnit.Pixel)};
        b.FlatAppearance.BorderColor=primary ? Gold : Color.FromArgb(117,91,55);
        b.Click += async (s,e) => await Run(action);
        Controls.Add(b);
        return b;
    }
    public UpdateCenter() {
        AutoScaleMode=AutoScaleMode.Dpi;
        AutoScaleDimensions=new SizeF(96,96);
        Text="Launcher  ·  한국어판 관리";
        ClientSize=new Size(672,342);
        StartPosition=FormStartPosition.CenterScreen;
        FormBorderStyle=FormBorderStyle.FixedSingle;
        MaximizeBox=false;
        BackColor=Color.FromArgb(23,20,18);
        ShowIcon=false;
        Caption("Launcher",32,19,320,52,36,Gold,true);
        Caption("한국어판 관리",517,28,135,37,18,Gold,true);
        Caption("한국어 패치와 3D 최적화를 함께 업데이트합니다.",33,75,613,32,19,Ivory,true);
        info=Caption("설치 상태 확인 중",34,112,606,32,15,Color.FromArgb(209,191,165));
        progress=new ProgressBar {Bounds=new Rectangle(37,155,597,4),Style=ProgressBarStyle.Continuous,Value=100};
        Controls.Add(progress);
        state=Caption("",34,169,612,61,16,Ivory);
        update=ActionButton("업데이트",36,185,"update",true);
        rollback=ActionButton("이전 버전 복구",235,189,"rollback");
        launch=ActionButton("게임 시작",438,196,"launch");
        Caption("복구해도 현재 저장 게임과 직접 만든 지도는 유지됩니다.",34,300,616,29,14,Color.FromArgb(195,174,145));
        FormClosing += (s,e) => { if (busy) e.Cancel=true; };
    }
    static Tuple<int,string> Call(string action) {
        var si = new ProcessStartInfo(Path.Combine(Here,@"python\python.exe"),
            "-B -X utf8 tools\\portable.py "+action) {
            WorkingDirectory=Root, RedirectStandardOutput=true, UseShellExecute=false,
            CreateNoWindow=true, StandardOutputEncoding=Encoding.UTF8 };
        using (var p=Process.Start(si)) {
            string text=p.StandardOutput.ReadToEnd().Trim();
            p.WaitForExit();
            return Tuple.Create(p.ExitCode,text);
        }
    }
    async Task Run(string action) {
        if (busy) return;
        busy=true;
        update.Enabled=launch.Enabled=rollback.Enabled=false;
        progress.Style=ProgressBarStyle.Marquee;
        state.Text=action=="launch" ? "게임 실행 중" : action=="rollback" ? "이전 버전을 검사하고 있습니다." :
                   action=="update" ? "새 버전과 게임 자료를 확인합니다. 검사 중 게임이 잠시 실행됩니다." : "설치 상태 확인 중";
        try {
            var result=await Task.Run(()=>Call(action));
            state.ForeColor=result.Item1==0 ? Ivory : Color.Salmon;
            string[] lines=result.Item2.Split('\n');
            if (result.Item1==0) {
                if (action!="launch") info.Text=lines[lines.Length-1].Trim();
                state.Text=action=="status" && info.Text.StartsWith("설치 전") ? "게임 자료를 준비한 후 업데이트를 누르십시오." :
                           action=="status" || action=="launch" ? "게임을 시작할 수 있습니다." : lines[0].Trim();
            } else state.Text=String.IsNullOrEmpty(result.Item2) ? "실행에 실패했습니다. 설치 상태를 확인하십시오." : result.Item2;
        } catch {
            state.Text="관리 파일을 찾을 수 없습니다. 휴대용 폴더 전체를 확인하십시오.";
        } finally {
            busy=false;
            progress.Style=ProgressBarStyle.Continuous;
            progress.Value=100;
            update.Enabled=launch.Enabled=rollback.Enabled=true;
        }
    }
    [STAThread] static int Main(string[] args) {
        if (args.Length==3 && args[0]=="--verify") {
            try {
                using(var rsa=new RSACryptoServiceProvider(new CspParameters(24){Flags=CspProviderFlags.CreateEphemeralKey})) {
                    rsa.PersistKeyInCsp=false;
                    rsa.FromXmlString(File.ReadAllText(Path.Combine(Root,@"tools\release-public.xml")));
                    return rsa.VerifyData(File.ReadAllBytes(args[1]),"SHA256",File.ReadAllBytes(args[2])) ? 0 : 2;
                }
            } catch { return 3; }
        }
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        using (var ui=new UpdateCenter()) {
            ui.Shown+=async(s,e)=>await ui.Run("status");
            Application.Run(ui);
        }
        return 0;
    }
}
