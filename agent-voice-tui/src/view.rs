//! Bind a caller-supplied NewtUI document. No agent, microphone or model I/O.
use anyhow::{ensure, Result};
use newtui::{
    editor::Editor,
    interface::{
        documents::{read, Format},
        runtime::{Extent, Inputs, Runtime},
        Bindings, Role, Source,
    },
    layout::Rect,
};
use ratatui::{
    style::{Color, Style},
    widgets::{Block, Borders, Paragraph, Wrap},
    Frame,
};
use std::collections::BTreeMap;

pub(crate) struct View {
    layout: Runtime,
    sources: BTreeMap<String, String>,
}

#[derive(Clone, Copy)]
pub(crate) enum Viewport {
    Text(u16),
    Selection(u16),
}

pub(crate) struct Screen<'a> {
    pub status: &'a str,
    pub content: &'a str,
    pub hints: &'a str,
    pub editor: &'a Editor,
    pub editing: bool,
    pub viewport: Viewport,
}

impl View {
    pub fn load() -> Result<Self> {
        match std::env::var_os("AGENT_VOICE_LAYOUT") {
            Some(file) => Self::bind(&std::fs::read_to_string(file)?),
            None => Self::bind(include_str!("../assets/layout.yaml")),
        }
    }

    pub fn bind(document: &str) -> Result<Self> {
        let bindings = Bindings::from([
            ("status", Source::Status),
            ("content", Source::Host),
            ("hints", Source::Host),
            ("draft", Source::Editor),
            ("editing", Source::Flag),
        ]);
        let layout = read(document, Format::Yaml, &bindings)?;
        let sources: BTreeMap<_, _> = layout
            .nodes()
            .filter_map(|node| Some((node.id.clone(), node.control.source()?.to_owned())))
            .collect();
        let mut editors = sources.iter().filter(|(_, source)| *source == "draft");
        let (id, _) = editors
            .next()
            .ok_or_else(|| anyhow::anyhow!("the layout needs a draft input"))?;
        ensure!(editors.next().is_none(), "expected one draft input");
        Ok(Self {
            layout: Runtime::new(layout, id),
            sources,
        })
    }

    pub fn paint(&mut self, frame: &mut Frame<'_>, screen: &Screen<'_>) -> Result<()> {
        let area = frame.area();
        let mut inputs = Inputs::default();
        inputs
            .metrics
            .flags
            .insert("editing".into(), screen.editing);
        let sizes = &mut inputs.metrics.sizes;
        sizes.insert("content".into(), Extent::rows(usize::from(area.height)));
        let hints = Paragraph::new(screen.hints).wrap(Wrap { trim: false });
        let hint_rows = hints.line_count(area.width);
        sizes.insert("hints".into(), Extent::rows(hint_rows.max(1)));
        sizes.insert(
            "draft".into(),
            Extent {
                rows: screen.editor.lines().len().max(2),
                cursor: screen.editor.cursor().0,
            },
        );
        self.layout.refresh(
            &inputs,
            Rect {
                x: area.x,
                y: area.y,
                width: area.width,
                height: area.height,
            },
        )?;
        self.layout.draw(frame, area, |frame, area, leaf, _| {
            let style = match leaf.role {
                Role::Status => Style::default().fg(Color::Cyan).bold(),
                Role::Muted => Style::default().fg(Color::Gray),
                Role::Human => Style::default().fg(Color::Yellow),
                Role::Input => Style::default().fg(Color::White).bg(Color::DarkGray),
                Role::Normal => Style::default(),
            };
            match self.sources[&leaf.address.node].as_str() {
                "status" => frame.render_widget(
                    Paragraph::new(format!("{}  |  {}", leaf.label, screen.status)).style(style),
                    area,
                ),
                "content" => {
                    let mut pane = Paragraph::new(screen.content).style(style);
                    if matches!(screen.viewport, Viewport::Text(_)) {
                        pane = pane.wrap(Wrap { trim: false });
                        if area.height > 2 && area.width > 4 {
                            pane = pane.block(
                                Block::default()
                                    .borders(Borders::ALL)
                                    .title(leaf.label.as_str()),
                            );
                        }
                    }
                    let top = match screen.viewport {
                        Viewport::Text(offset) => {
                            let last = pane
                                .line_count(area.width)
                                .saturating_sub(usize::from(area.height));
                            offset.min(u16::try_from(last).unwrap_or(u16::MAX))
                        }
                        Viewport::Selection(row) => {
                            row.saturating_add(1).saturating_sub(area.height)
                        }
                    };
                    frame.render_widget(pane.scroll((top, 0)), area);
                }
                "hints" => frame.render_widget(hints.clone().style(style), area),
                "draft" => {
                    frame.render_widget(
                        Block::default().style(if leaf.enabled { style } else { style.dim() }),
                        area,
                    );
                    frame.render_widget(screen.editor, area);
                }
                _ => unreachable!("source checked during binding"),
            }
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use newtui::editor::Edit;
    use ratatui::{backend::TestBackend, Terminal};

    #[test]
    fn supplied_layout_projects_the_same_editor_at_wide_and_narrow_sizes() {
        let source = include_str!("../assets/layout.yaml");
        assert!(View::bind(&source.replace("source: draft", "source: missing")).is_err());
        let mut view = View::bind(
            &source
                .replace("Agent Voice", "Workshop")
                .replace("id: composer", "id: review"),
        )
        .unwrap();
        let mut editor = Editor::new(Edit::Emacs);
        editor.insert("review me");
        for (width, height) in [(80, 18), (24, 7), (80, 18)] {
            let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
            terminal
                .draw(|frame| {
                    view.paint(
                        frame,
                        &Screen {
                            status: "idle",
                            content: "previous",
                            hints: "Enter send",
                            editor: &editor,
                            editing: true,
                            viewport: Viewport::Text(0),
                        },
                    )
                    .unwrap()
                })
                .unwrap();
            let text: String = terminal
                .backend()
                .buffer()
                .content
                .iter()
                .map(|cell| cell.symbol())
                .collect();
            assert!(text.contains("Workshop"), "{text}");
            assert!(text.contains("review me"), "{text}");
            assert!(view.layout.region("review").unwrap().enabled);
        }
    }

    #[test]
    fn the_selected_row_stays_visible_in_the_document_body() {
        let mut view = View::bind(include_str!("../assets/layout.yaml")).unwrap();
        let editor = Editor::new(Edit::Emacs);
        let rows = format!(
            "{}> chosen",
            "a very long device description that would wrap\n".repeat(19)
        );
        for (width, height) in [(28, 9), (80, 18)] {
            let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
            terminal
                .draw(|frame| {
                    view.paint(
                        frame,
                        &Screen {
                            status: "idle",
                            content: &rows,
                            hints: "Select",
                            editor: &editor,
                            editing: false,
                            viewport: Viewport::Selection(19),
                        },
                    )
                    .unwrap()
                })
                .unwrap();
            let text: String = terminal
                .backend()
                .buffer()
                .content
                .iter()
                .map(|cell| cell.symbol())
                .collect();
            assert!(text.contains("> chosen"), "{text}");
        }
    }
}
