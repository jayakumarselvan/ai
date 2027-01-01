import { Modal, NumberInput } from "@carbon/react";

export interface GenerationSettings {
  temperature: number;
  maxTokens: number;
}

interface Props {
  open: boolean;
  settings: GenerationSettings;
  onChange: (settings: GenerationSettings) => void;
  onClose: () => void;
}

export default function SettingsModal({ open, settings, onChange, onClose }: Props) {
  return (
    <Modal
      open={open}
      modalHeading="Settings"
      passiveModal
      size="sm"
      onRequestClose={onClose}
    >
      <div className="settings-fields">
        <NumberInput
          id="setting-temperature"
          label="Temperature"
          helperText="Higher values give more varied answers."
          min={0}
          max={2}
          step={0.1}
          value={settings.temperature}
          onChange={(_event: unknown, state: { value: string | number }) => {
            const value = Number(state.value);
            if (Number.isFinite(value)) onChange({ ...settings, temperature: Math.min(2, Math.max(0, value)) });
          }}
        />
        <NumberInput
          id="setting-max-tokens"
          label="Maximum answer length (tokens)"
          min={1}
          max={8192}
          step={64}
          value={settings.maxTokens}
          onChange={(_event: unknown, state: { value: string | number }) => {
            const value = Math.round(Number(state.value));
            if (Number.isFinite(value)) onChange({ ...settings, maxTokens: Math.min(8192, Math.max(1, value)) });
          }}
        />
      </div>
    </Modal>
  );
}
