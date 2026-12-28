use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;
use std::path::PathBuf;
use std::sync::mpsc;
use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::Shell::{
    Shell_NotifyIconW, NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NOTIFYICONDATAW,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    AppendMenuW, CreatePopupMenu, CreateWindowExW, DefWindowProcW, DestroyIcon, DestroyMenu,
    DestroyWindow, DispatchMessageW, GetCursorPos, GetMessageW, LoadImageW, PostQuitMessage,
    RegisterClassW, SetForegroundWindow, TrackPopupMenu, TranslateMessage, IMAGE_ICON,
    LR_DEFAULTSIZE, LR_LOADFROMFILE, MF_STRING, MSG, TPM_BOTTOMALIGN, TPM_LEFTALIGN, WM_COMMAND,
    WM_DESTROY, WM_LBUTTONDBLCLK, WM_RBUTTONUP, WM_USER, WNDCLASSW,
};

#[derive(Debug, Clone)]
pub enum TrayEvent {
    ShowWindow,
    Wake,
    Sleep,
    EcoMode,
    BalancedMode,
    Exit,
}

const WM_TRAY_CALLBACK: u32 = WM_USER + 42;
const CMD_SHOW: usize = 1001;
const CMD_WAKE: usize = 1002;
const CMD_SLEEP: usize = 1003;
const CMD_ECO: usize = 1004;
const CMD_PERF: usize = 1005;
const CMD_EXIT: usize = 1006;

fn to_wide(s: &str) -> Vec<u16> {
    OsStr::new(s).encode_wide().chain(std::iter::once(0)).collect()
}

static mut TRAY_TX: Option<mpsc::Sender<TrayEvent>> = None;

pub fn spawn_tray_thread(ico_path: PathBuf, tx: mpsc::Sender<TrayEvent>) {
    std::thread::spawn(move || unsafe {
        TRAY_TX = Some(tx);
        let hinst = GetModuleHandleW(std::ptr::null());
        let cls_name = to_wide("BCAssistantTrayClass");
        let wc = WNDCLASSW {
            style: 0,
            lpfnWndProc: Some(tray_wnd_proc),
            cbClsExtra: 0,
            cbWndExtra: 0,
            hInstance: hinst,
            hIcon: std::ptr::null_mut(),
            hCursor: std::ptr::null_mut(),
            hbrBackground: std::ptr::null_mut(),
            lpszMenuName: std::ptr::null(),
            lpszClassName: cls_name.as_ptr(),
        };
        RegisterClassW(&wc);

        let win_name = to_wide("BCAssistantTray");
        let hwnd = CreateWindowExW(
            0,
            cls_name.as_ptr(),
            win_name.as_ptr(),
            0,
            0,
            0,
            0,
            0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            hinst,
            std::ptr::null(),
        );
        if hwnd.is_null() {
            return;
        }

        let ico_w = to_wide(&ico_path.to_string_lossy());
        let hicon = LoadImageW(
            std::ptr::null_mut(),
            ico_w.as_ptr(),
            IMAGE_ICON,
            32,
            32,
            LR_LOADFROMFILE | LR_DEFAULTSIZE,
        );

        let mut nid: NOTIFYICONDATAW = std::mem::zeroed();
        nid.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
        nid.hWnd = hwnd;
        nid.uID = 1;
        nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
        nid.uCallbackMessage = WM_TRAY_CALLBACK;
        nid.hIcon = hicon;
        let tip = to_wide("BC Assistant");
        let copy_len = tip.len().min(nid.szTip.len());
        nid.szTip[..copy_len].copy_from_slice(&tip[..copy_len]);
        Shell_NotifyIconW(NIM_ADD, &nid);

        let mut msg: MSG = std::mem::zeroed();
        while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        Shell_NotifyIconW(NIM_DELETE, &nid);
        if !hicon.is_null() {
            DestroyIcon(hicon);
        }
    });
}

unsafe extern "system" fn tray_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_TRAY_CALLBACK => {
            let ev = (lparam & 0xFFFF) as u32;
            if ev == WM_LBUTTONDBLCLK {
                if let Some(tx) = &*(&raw const TRAY_TX) {
                    let _ = tx.send(TrayEvent::ShowWindow);
                }
            } else if ev == WM_RBUTTONUP {
                let hmenu = CreatePopupMenu();
                if !hmenu.is_null() {
                    AppendMenuW(hmenu, MF_STRING, CMD_SHOW, to_wide("Open BC Assistant").as_ptr());
                    AppendMenuW(hmenu, MF_STRING, CMD_WAKE, to_wide("Wake BC").as_ptr());
                    AppendMenuW(hmenu, MF_STRING, CMD_SLEEP, to_wide("Sleep BC").as_ptr());
                    AppendMenuW(hmenu, MF_STRING, CMD_PERF, to_wide("Balanced Mode").as_ptr());
                    AppendMenuW(hmenu, MF_STRING, CMD_ECO, to_wide("Power Saver Mode").as_ptr());
                    AppendMenuW(hmenu, MF_STRING, CMD_EXIT, to_wide("Exit").as_ptr());

                    let mut pt = std::mem::zeroed();
                    GetCursorPos(&mut pt);
                    SetForegroundWindow(hwnd);
                    TrackPopupMenu(hmenu, TPM_LEFTALIGN | TPM_BOTTOMALIGN, pt.x, pt.y, 0, hwnd, std::ptr::null());
                    DestroyMenu(hmenu);
                }
            }
            0
        }
        WM_COMMAND => {
            let cmd = wparam & 0xFFFF;
            if let Some(tx) = &*(&raw const TRAY_TX) {
                match cmd {
                    CMD_SHOW => { let _ = tx.send(TrayEvent::ShowWindow); }
                    CMD_WAKE => { let _ = tx.send(TrayEvent::Wake); }
                    CMD_SLEEP => { let _ = tx.send(TrayEvent::Sleep); }
                    CMD_ECO => { let _ = tx.send(TrayEvent::EcoMode); }
                    CMD_PERF => { let _ = tx.send(TrayEvent::BalancedMode); }
                    CMD_EXIT => {
                        let _ = tx.send(TrayEvent::Exit);
                        DestroyWindow(hwnd);
                    }
                    _ => {}
                }
            }
            0
        }
        WM_DESTROY => {
            PostQuitMessage(0);
            0
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}
