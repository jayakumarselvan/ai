import { Add, Book } from "@carbon/icons-react";
import { Button, Modal, OverflowMenu, OverflowMenuItem, TextInput } from "@carbon/react";
import { useState } from "react";

import type { SessionSummary } from "../api/types";

interface Props {
  sessions: SessionSummary[];
  activeId: string | null;
  view: "chat" | "kb";
  onSelect: (id: string) => void;
  onNew: () => void;
  onRename: (id: string, title: string) => void | Promise<void>;
  onDelete: (id: string) => void | Promise<void>;
  onOpenKb: () => void;
}

export default function Sidebar({ sessions, activeId, view, onSelect, onNew, onRename, onDelete, onOpenKb }: Props) {
  const [renaming, setRenaming] = useState<SessionSummary | null>(null);
  const [draftTitle, setDraftTitle] = useState("");
  const [deleting, setDeleting] = useState<SessionSummary | null>(null);

  const submitRename = () => {
    const title = draftTitle.trim();
    if (renaming && title) onRename(renaming.id, title);
    setRenaming(null);
  };

  return (
    <aside className="sidebar" aria-label="Chat history">
      <div className="sidebar__actions">
        <Button kind="primary" size="md" renderIcon={Add} onClick={onNew} className="sidebar__new">
          New chat
        </Button>
      </div>

      <nav className="sidebar__list" aria-label="Past chats">
        {sessions.length === 0 ? (
          <p className="sidebar__empty">No chats yet.</p>
        ) : (
          <ul>
            {sessions.map((session) => (
              <li key={session.id} className="sidebar__item">
                <button
                  type="button"
                  className={`sidebar__select${view === "chat" && session.id === activeId ? " sidebar__select--active" : ""}`}
                  aria-current={view === "chat" && session.id === activeId ? "page" : undefined}
                  onClick={() => onSelect(session.id)}
                >
                  <span className="sidebar__title">{session.title}</span>
                </button>
                <OverflowMenu aria-label={`Actions for ${session.title}`} size="sm" flipped>
                  <OverflowMenuItem
                    itemText="Rename"
                    onClick={() => {
                      setDraftTitle(session.title);
                      setRenaming(session);
                    }}
                  />
                  <OverflowMenuItem itemText="Delete" isDelete hasDivider onClick={() => setDeleting(session)} />
                </OverflowMenu>
              </li>
            ))}
          </ul>
        )}
      </nav>

      <div className="sidebar__footer">
        <Button
          kind={view === "kb" ? "secondary" : "ghost"}
          size="md"
          renderIcon={Book}
          onClick={onOpenKb}
          className="sidebar__kb"
        >
          Knowledge base
        </Button>
      </div>

      <Modal
        open={renaming !== null}
        modalHeading="Rename chat"
        primaryButtonText="Save"
        secondaryButtonText="Cancel"
        primaryButtonDisabled={draftTitle.trim() === ""}
        size="xs"
        onRequestClose={() => setRenaming(null)}
        onRequestSubmit={submitRename}
      >
        <TextInput
          id="rename-title"
          labelText="Chat title"
          maxLength={80}
          value={draftTitle}
          data-modal-primary-focus
          onChange={(event: React.ChangeEvent<HTMLInputElement>) => setDraftTitle(event.target.value)}
          onKeyDown={(event: React.KeyboardEvent) => {
            if (event.key === "Enter") submitRename();
          }}
        />
      </Modal>

      <Modal
        open={deleting !== null}
        danger
        modalHeading="Delete this chat?"
        primaryButtonText="Delete"
        secondaryButtonText="Cancel"
        size="xs"
        onRequestClose={() => setDeleting(null)}
        onRequestSubmit={() => {
          if (deleting) onDelete(deleting.id);
          setDeleting(null);
        }}
      >
        <p>{deleting ? `"${deleting.title}" will be removed.` : ""}</p>
      </Modal>
    </aside>
  );
}
