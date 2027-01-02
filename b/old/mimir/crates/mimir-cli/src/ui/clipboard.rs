// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.
// Mimir adapted clipboard path conversion under Apache-2.0. See crates/mimir-cli/NOTICE.

use std::{
    fmt,
    io::{self, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use base64::Engine as _;
use image::{DynamicImage, ImageFormat};
use mimir_types::{ImageDetail, ImageSource};
use tempfile::Builder;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipboardImage {
    path: PathBuf,
}

impl ClipboardImage {
    fn new(path: PathBuf) -> Self {
        Self { path }
    }

    pub(crate) fn into_source(self) -> ImageSource {
        ImageSource::local_path(self.path.to_string_lossy(), Some(ImageDetail::High))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ImageReadError {
    ClipboardUnavailable(String),
    NoImage(String),
    EncodeFailed(String),

    StoreFailed(String),
}

impl fmt::Display for ImageReadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ClipboardUnavailable(message) => {
                write!(formatter, "clipboard unavailable: {message}")
            }
            Self::NoImage(message) => write!(formatter, "no image on clipboard: {message}"),
            Self::EncodeFailed(message) => write!(formatter, "could not encode image: {message}"),

            Self::StoreFailed(message) => write!(formatter, "could not store image: {message}"),
        }
    }
}

impl std::error::Error for ImageReadError {}

pub(crate) fn read_clipboard_image() -> Result<ClipboardImage, ImageReadError> {
    match read_native_clipboard_image() {
        Ok(image) => Ok(image),
        Err(error) => {
            #[cfg(target_os = "linux")]
            {
                try_wsl_clipboard_image(&error).or(Err(error))
            }
            #[cfg(not(target_os = "linux"))]
            {
                Err(error)
            }
        }
    }
}

fn read_native_clipboard_image() -> Result<ClipboardImage, ImageReadError> {
    let mut clipboard = arboard::Clipboard::new()
        .map_err(|error| ImageReadError::ClipboardUnavailable(error.to_string()))?;
    if let Some(image) = clipboard_file_list_image(&mut clipboard)? {
        return Ok(image);
    }
    read_direct_clipboard_image(&mut clipboard)
}

fn clipboard_file_list_image(
    clipboard: &mut arboard::Clipboard,
) -> Result<Option<ClipboardImage>, ImageReadError> {
    for path in clipboard.get().file_list().unwrap_or_default() {
        let Ok(image) = image::open(path) else {
            continue;
        };
        return keep_temp_png(&image).map(Some);
    }
    Ok(None)
}

fn read_direct_clipboard_image(
    clipboard: &mut arboard::Clipboard,
) -> Result<ClipboardImage, ImageReadError> {
    let image = clipboard
        .get_image()
        .map_err(|error| ImageReadError::NoImage(error.to_string()))?;
    let width = u32::try_from(image.width)
        .map_err(|_| ImageReadError::EncodeFailed("clipboard image width is too large".into()))?;
    let height = u32::try_from(image.height)
        .map_err(|_| ImageReadError::EncodeFailed("clipboard image height is too large".into()))?;
    let rgba = image::RgbaImage::from_raw(width, height, image.bytes.into_owned())
        .ok_or_else(|| ImageReadError::EncodeFailed("invalid RGBA clipboard buffer".into()))?;
    keep_temp_png(&DynamicImage::ImageRgba8(rgba))
}

pub(crate) fn read_image_path(path: &Path) -> Result<ClipboardImage, ImageReadError> {
    let image = image::open(path).map_err(|error| {
        ImageReadError::NoImage(format!(
            "{} is not a readable image: {error}",
            path.display()
        ))
    })?;
    keep_temp_png(&image)
}

pub(crate) fn validate_image_path(path: &Path) -> Result<(), ImageReadError> {
    image::open(path).map_err(|error| {
        ImageReadError::NoImage(format!(
            "{} is not a readable image: {error}",
            path.display()
        ))
    })?;
    Ok(())
}

pub(crate) fn normalize_pasted_path(pasted: &str) -> Option<PathBuf> {
    let pasted = pasted.trim();
    if pasted.is_empty() {
        return None;
    }

    let unquoted = pasted
        .strip_prefix('"')
        .and_then(|value| value.strip_suffix('"'))
        .or_else(|| {
            pasted
                .strip_prefix('\'')
                .and_then(|value| value.strip_suffix('\''))
        })
        .unwrap_or(pasted);

    if let Ok(url) = url::Url::parse(unquoted)
        && url.scheme() == "file"
    {
        return url.to_file_path().ok();
    }

    if let Some(path) = normalize_windows_path(unquoted) {
        return Some(path);
    }

    let parts = shlex::Shlex::new(pasted).collect::<Vec<_>>();
    if parts.len() != 1 {
        return None;
    }
    let part = parts.into_iter().next()?;
    normalize_windows_path(&part).or_else(|| Some(PathBuf::from(part)))
}

#[cfg(target_os = "linux")]
fn convert_windows_path_to_wsl(input: &str) -> Option<PathBuf> {
    if input.starts_with("\\\\") {
        return None;
    }
    let drive_letter = input.chars().next()?.to_ascii_lowercase();
    if !drive_letter.is_ascii_lowercase() || input.get(1..2) != Some(":") {
        return None;
    }

    let mut result = PathBuf::from(format!("/mnt/{drive_letter}"));
    for component in input
        .get(2..)?
        .trim_start_matches(['\\', '/'])
        .split(['\\', '/'])
        .filter(|component| !component.is_empty())
    {
        result.push(component);
    }
    Some(result)
}

fn normalize_windows_path(input: &str) -> Option<PathBuf> {
    let drive = input
        .chars()
        .next()
        .is_some_and(|character| character.is_ascii_alphabetic())
        && input.get(1..2) == Some(":")
        && input
            .get(2..3)
            .is_some_and(|separator| separator == "\\" || separator == "/");
    let unc = input.starts_with("\\\\");
    if !drive && !unc {
        return None;
    }

    #[cfg(target_os = "linux")]
    {
        if is_probably_wsl()
            && let Some(converted) = convert_windows_path_to_wsl(input)
        {
            return Some(converted);
        }
    }

    Some(PathBuf::from(input))
}

#[cfg(target_os = "linux")]
fn try_wsl_clipboard_image(error: &ImageReadError) -> Result<ClipboardImage, ImageReadError> {
    if !is_probably_wsl()
        || !matches!(
            error,
            ImageReadError::ClipboardUnavailable(_) | ImageReadError::NoImage(_)
        )
    {
        return Err(error.clone());
    }

    let script = r"[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $img = Get-Clipboard -Format Image; if ($null -eq $img) { exit 1 }; $path = [System.IO.Path]::ChangeExtension([System.IO.Path]::GetTempFileName(), 'png'); $img.Save($path, [System.Drawing.Imaging.ImageFormat]::Png); Write-Output $path";
    for program in ["powershell.exe", "pwsh", "powershell"] {
        let mut command = Command::new(program);
        if program != "pwsh" {
            // Windows PowerShell must not inherit PowerShell 7's module paths.
            command.env_remove("PSModulePath");
        }
        let output = command.args(["-NoProfile", "-Command", script]).output();
        let Ok(output) = output else {
            continue;
        };
        if !output.status.success() {
            continue;
        }
        let windows_path = String::from_utf8_lossy(&output.stdout).trim().to_string();
        let Some(path) = convert_windows_path_to_wsl(&windows_path) else {
            continue;
        };
        let image =
            image::open(&path).map_err(|error| ImageReadError::EncodeFailed(error.to_string()))?;
        let result = keep_temp_png(&image);
        let _ = std::fs::remove_file(path);
        return result;
    }

    Err(ImageReadError::NoImage(
        "Windows clipboard did not contain an image".to_string(),
    ))
}

#[cfg(target_os = "linux")]
fn is_probably_wsl() -> bool {
    std::fs::read_to_string("/proc/version").is_ok_and(|version| {
        let version = version.to_lowercase();
        version.contains("microsoft") || version.contains("wsl")
    }) || std::env::var_os("WSL_DISTRO_NAME").is_some()
        || std::env::var_os("WSL_INTEROP").is_some()
}

fn keep_temp_png(image: &DynamicImage) -> Result<ClipboardImage, ImageReadError> {
    let mut file = Builder::new()
        .prefix("mimir-clipboard-")
        .suffix(".png")
        .tempfile()
        .map_err(|error| ImageReadError::StoreFailed(error.to_string()))?;
    image
        .write_to(&mut file, ImageFormat::Png)
        .map_err(|error| ImageReadError::EncodeFailed(error.to_string()))?;
    let (_, path) = file
        .keep()
        .map_err(|error| ImageReadError::StoreFailed(error.error.to_string()))?;
    Ok(ClipboardImage::new(path))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CopyMethod {
    NativeCommand,
    TerminalAndNative,
    TerminalSequence,
}

pub(crate) fn copy_text(text: &str) -> io::Result<CopyMethod> {
    let terminal_result = write_osc52(&mut io::stdout(), text);
    let native_result = native_copy(text);
    match (terminal_result, native_result) {
        (Ok(()), Ok(())) => Ok(CopyMethod::TerminalAndNative),
        (Ok(()), Err(_)) => Ok(CopyMethod::TerminalSequence),
        (Err(_), Ok(())) => Ok(CopyMethod::NativeCommand),
        (Err(terminal_error), Err(native_error)) => Err(io::Error::other(format!(
            "terminal clipboard failed: {terminal_error}; native clipboard failed: {native_error}"
        ))),
    }
}

fn native_copy(text: &str) -> io::Result<()> {
    run_copy_commands(&native_copy_commands(), text)
}

fn run_copy_commands(commands: &[CopyCommand], text: &str) -> io::Result<()> {
    for &command in commands {
        if run_copy_command(command, text).is_ok() {
            return Ok(());
        }
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        "no native clipboard command succeeded",
    ))
}

#[cfg(target_os = "macos")]
fn native_copy_commands() -> Vec<CopyCommand> {
    vec![CopyCommand::new("pbcopy", &[])]
}

#[cfg(target_os = "windows")]
fn native_copy_commands() -> Vec<CopyCommand> {
    vec![CopyCommand::new("clip.exe", &[])]
}

#[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
fn native_copy_commands() -> Vec<CopyCommand> {
    vec![
        CopyCommand::new("wl-copy", &[]),
        CopyCommand::new("xclip", &["-selection", "clipboard"]),
        CopyCommand::new("xsel", &["--clipboard", "--input"]),
    ]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CopyCommand {
    program: &'static str,
    args: &'static [&'static str],
}

impl CopyCommand {
    const fn new(program: &'static str, args: &'static [&'static str]) -> Self {
        Self { program, args }
    }
}

fn run_copy_command(command: CopyCommand, text: &str) -> io::Result<()> {
    let mut child = Command::new(command.program)
        .args(command.args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    let stdin = child
        .stdin
        .as_mut()
        .ok_or_else(|| io::Error::other("clipboard command stdin unavailable"))?;
    stdin.write_all(text.as_bytes())?;
    let status = child.wait()?;
    if status.success() {
        Ok(())
    } else {
        Err(io::Error::other("clipboard command failed"))
    }
}

fn write_osc52(writer: &mut impl Write, text: &str) -> io::Result<()> {
    let encoded = base64::engine::general_purpose::STANDARD.encode(text.as_bytes());
    write!(writer, "\x1b]52;c;{encoded}\x07")?;
    writer.flush()
}
